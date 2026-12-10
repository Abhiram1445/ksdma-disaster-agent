import json
import random
from pathlib import Path
from datasets import Dataset, DatasetDict

SYSTEM_PROMPT = """You are the KSDMA Citizen Triage Parser. Extract structured emergency intelligence from raw Malayalam, Manglish, or English citizen reports in Kerala.
Return ONLY valid JSON with exact keys:
- "district": Kerala district name (one of the 14 Kerala districts, or "Unknown")
- "panchayat_or_location": Specific town, village, panchayat, or landmark mentioned
- "hazard_type": Normalized hazard category (e.g., Landslide, Flash Flood, Dam Release, Coastal Surge, Road Blockage, Building Collapse, Medical Emergency)
- "urgency": One of "CRITICAL", "HIGH", "MODERATE", "LOW"
- "english_summary": Clear 1-2 sentence English operational summary of the situation and casualties/trapped people if mentioned."""

ALL_14_DISTRICTS = [
    "Thiruvananthapuram", "Kollam", "Pathanamthitta", "Alappuzha",
    "Kottayam", "Idukki", "Ernakulam", "Thrissur", "Palakkad",
    "Malappuram", "Kozhikode", "Wayanad", "Kannur", "Kasaragod"
]

# 10+ distinct towns, panchayats, dams, and landmarks per district (140 total)
KERALA_LOCATIONS = {
    "Thiruvananthapuram": ["Neyyattinkara", "Varkala", "Nedumangad", "Ponmudi", "Vizhinjam", "Kazhakkoottam", "Aruvikkara", "Attingal", "Kattakada", "Vellarada"],
    "Kollam": ["Kottarakkara", "Karunagappally", "Punalur", "Thenmala", "Paravur", "Sasthamkotta", "Anchal", "Kadakkal", "Chadayamangalam", "Kundara"],
    "Pathanamthitta": ["Adoor", "Thiruvalla", "Ranni", "Konni", "Kozhencherry", "Pampa", "Gavi", "Pandalam", "Mallappally", "Seethathode"],
    "Alappuzha": ["Cherthala", "Kayamkulam", "Kuttanad", "Mavelikkara", "Ambalappuzha", "Haripad", "Thottappally", "Chengannur", "Edathua", "Mararikkulam"],
    "Kottayam": ["Pala", "Changanassery", "Mundakayam", "Erattupetta", "Vaikom", "Kumarakom", "Koottickal", "Ettumanoor", "Kanjirappally", "Pampady"],
    "Idukki": ["Munnar", "Thodupuzha", "Adimali", "Kattappana", "Peermade", "Devikulam", "Rajamala", "Cheruthoni", "Nedumkandam", "Vagamon"],
    "Ernakulam": ["Aluva", "Kothamangalam", "Muvattupuzha", "Perumbavoor", "Fort Kochi", "Kakkanad", "Angamaly", "North Paravur", "Piravom", "Kolenchery"],
    "Thrissur": ["Chalakudy", "Athirappilly", "Guruvayur", "Kodungallur", "Irinjalakuda", "Wadakkanchery", "Kunnamkulam", "Chavakkad", "Peechi", "Koratty"],
    "Palakkad": ["Ottapalam", "Mannarkkad", "Attappadi", "Chittur", "Malampuzha", "Alathur", "Nenmara", "Shoranur", "Pattambi", "Walayar"],
    "Malappuram": ["Nilambur", "Manjeri", "Tirur", "Perinthalmanna", "Ponnani", "Kottakkal", "Vazhikkadavu", "Edakkara", "Kondotty", "Tanur"],
    "Kozhikode": ["Thamarassery", "Vatakara", "Koyilandy", "Kodenchery", "Puthuppady", "Beypore", "Kakkayam", "Perambra", "Mukkam", "Balussery"],
    "Wayanad": ["Meppadi", "Sulthan Bathery", "Mananthavady", "Kalpetta", "Vythiri", "Chooralmala", "Mundakkai", "Pulpally", "Panamaram", "Thirunelli"],
    "Kannur": ["Taliparamba", "Payyanur", "Thalassery", "Iritty", "Koothuparamba", "Aralam", "Mattannur", "Sreekandapuram", "Panoor", "Kottiyoor"],
    "Kasaragod": ["Kanhangad", "Nileshwaram", "Manjeshwar", "Uppala", "Vellarikundu", "Bekal", "Cheruvathur", "Trikaripur", "Hosdurg", "Panathady"]
}

def inflect_loc(loc: str) -> dict:
    ends_vowel = loc[-1].lower() in ("a", "e", "i", "o", "u")
    return {
        "loc": loc,
        "loc_il": f"{loc}yil" if ends_vowel else f"{loc}il",
        "loc_ile": f"{loc}yile" if ends_vowel else f"{loc}ile",
        "loc_nte": f"{loc}yude" if ends_vowel else f"{loc}nte",
    }

# (explicit_district, text_template, hazard_type, urgency, summary_template)
TEMPLATES = [
    # --- Landslide (urulpottal / mannidichil) ---
    (False, "{loc_il} rathri muthal valiya urulpottal undayi, veedukal manninadiyil pettu aalukal kudungi kidakkunnu.",
     "Landslide", "CRITICAL", "A major landslide occurred in {loc}, {dist}, burying houses with residents trapped inside."),
    (False, "{loc_ile} churathil shaktamaya mannidichil undayi boulders roadil veenu gathagatham ninnu.",
     "Landslide", "HIGH", "A severe mudslide along the ghat road in {loc}, {dist}, deposited boulders onto the road and halted traffic."),
    (True, "{dist} jillayile {loc_il} kunnu idinju veedinte mukalil veenu, rantu perkk saramaya parikkund.",
     "Landslide", "CRITICAL", "A hillside collapsed onto a house in {loc}, {dist}, leaving two people seriously injured."),
    (False, "Heavy landslide near {loc}, huge rocks and mud blocking both lanes completely.",
     "Landslide", "HIGH", "A heavy landslide near {loc} in {dist} has completely blocked both lanes with rocks and mud."),
    (False, "{loc} ഭാഗത്ത് ശക്തമായ മഴയെ തുടർന്ന് ഉരുൾപൊട്ടൽ ഉണ്ടായി. നിരവധി കുടുംബങ്ങൾ ഒറ്റപ്പെട്ടു.",
     "Landslide", "CRITICAL", "A landslide triggered by heavy rainfall in {loc}, {dist}, has isolated several families."),
    (False, "{loc_nte} aduthulla malayoram bhagathu mannu idinju thazhekk veenu, samീപത്തെ veedukal bhishaniyil aanu.",
     "Landslide", "HIGH", "Soil collapsed down a slope in the hilly area near {loc}, {dist}, threatening nearby homes."),
    (False, "{loc_il} cheriya thothil mannidichil undayi, oru lane vazhi mathrame vandi pokunnullu.",
     "Landslide", "MODERATE", "A minor mudslide in {loc}, {dist}, has restricted vehicle movement to a single lane."),

    # --- Flash Flood (malavellappachil / pettennu vellam keri) ---
    (False, "{loc} townil pettennu vellam keri, ground floor full mukki. Kuttikalum prayamayavarum terrace-il nilkkunnu.",
     "Flash Flood", "CRITICAL", "Sudden flash flooding in {loc}, {dist}, submerged ground floors, stranding children and elderly residents on rooftops."),
    (True, "{dist} {loc_il} malavellappachil undayi kadakalilum veedukalilum vellam irachukeri.",
     "Flash Flood", "HIGH", "Flash floods swept into shops and houses in {loc}, {dist}."),
    (False, "Sudden flash flood in {loc} stream, water level rose 6 feet in 20 minutes and vehicles washed away.",
     "Flash Flood", "CRITICAL", "Rapid flash flooding in {loc}, {dist}, raised water levels by six feet in 20 minutes and swept away vehicles."),
    (False, "{loc} ടൗണിൽ പെട്ടെന്ന് മലവെള്ളപ്പാച്ചിൽ ഉണ്ടായി, ആളുകൾ കടകളിൽ കുടുങ്ങിക്കിടക്കുന്നു.",
     "Flash Flood", "CRITICAL", "Flash flooding struck {loc} town in {dist}, trapping people inside shops."),
    (False, "{loc_ile} thodu niranju pettennu roadilekku vellam keri, bike yathrakkar kudungi.",
     "Flash Flood", "HIGH", "An overflowing stream caused sudden flooding onto the road in {loc}, {dist}, stranding two-wheeler riders."),

    # --- Flood (vellappokkam / puzha karakavinju) ---
    (False, "{loc_il} puzha karakavinju thazhnna pradheshangalil vellappokkam ruxhamayi, camp thurakkanam.",
     "Flood", "HIGH", "River overflow has caused severe flooding in low-lying areas of {loc}, {dist}; relief camps need to be opened."),
    (False, "{loc_ile} 40-olam veedukalil vellam keri, kudumbangale maattipparppikkan boat venam.",
     "Flood", "HIGH", "Around 40 houses in {loc}, {dist}, are flooded, requiring boats to evacuate families."),
    (True, "{dist} jillayile {loc} panchayathil vellapokkam karanam janangal ottappettu kidakkunnu.",
     "Flood", "CRITICAL", "Residents in {loc} panchayat, {dist}, are completely isolated due to widespread flooding."),
    (False, "{loc} പ്രദേശത്ത് പുഴ കരകവിഞ്ഞ് വീടുകളിൽ വെള്ളം കയറി. പ്രായമായവരെ മാറ്റാൻ സഹായം വേണം.",
     "Flood", "HIGH", "River overflow in {loc}, {dist}, has flooded homes, requiring assistance to evacuate elderly residents."),
    (False, "Waterlogging and knee-deep floodwater inside residential colony at {loc}, power supply cut.",
     "Flood", "MODERATE", "Knee-deep floodwater has entered a residential colony in {loc}, {dist}, and electricity has been disconnected."),

    # --- Road Blockage / Fallen Tree (maram veenu / vazhi thadassam) ---
    (False, "{loc} junctionil valiya maram veenu traffic full thadassam aanu, ambulance polum pokan vayya.",
     "Road Blockage", "HIGH", "A large fallen tree at {loc} junction in {dist} has completely blocked traffic, preventing even ambulances from passing."),
    (False, "{loc} vazhi pokunna main roadil maram odinju veenu gathagatham mudangi, aarkkum parikkilla.",
     "Road Blockage", "MODERATE", "A fallen tree is blocking the main road near {loc} in {dist}; no injuries reported."),
    (True, "{dist} {loc_il} shaktamaya kaattil thengu veenu veedinte roof thakarnnu.",
     "Building Collapse", "HIGH", "Strong winds uprooted a coconut tree onto a house roof in {loc}, {dist}, causing structural roof collapse."),
    (False, "{loc} റോഡിൽ മരം വീണ് ഗതാഗതം പൂർണ്ണമായും തടസ്സപ്പെട്ടു. ഫയർഫോഴ്സ് എത്തണം.",
     "Road Blockage", "MODERATE", "A fallen tree has completely blocked road traffic in {loc}, {dist}; Fire Force assistance is needed."),
    (False, "Large banyan tree uprooted across the state highway near {loc}, causing a 2 km traffic block.",
     "Road Blockage", "MODERATE", "An uprooted tree across the state highway near {loc} in {dist} has caused a two-kilometer traffic jam."),

    # --- Downed Electric Pole / Live Wire (kambi potti / post odinju) ---
    (False, "{loc} bus stop aduthu electric post odinju veenu, live wire roadil kidakkunnu.",
     "Downed Electric Pole / Live Wire", "CRITICAL", "An electric pole snapped near {loc} bus stop in {dist}, leaving a live wire exposed on the road."),
    (False, "{loc_il} kambi potti vellathil kidakkunnu, aarelum chavittiyal apakadam undakum, KSEB varanam.",
     "Downed Electric Pole / Live Wire", "CRITICAL", "A snapped electrical wire is lying in floodwater in {loc}, {dist}, creating an immediate electrocution hazard."),
    (False, "{loc} ഭാഗത്ത് വൈദ്യുതി പോസ്റ്റ് ഒടിഞ്ഞ് റോഡിലേക്ക് വീണു, ലൈൻ ഓഫ് ആക്കണം.",
     "Downed Electric Pole / Live Wire", "HIGH", "An electricity pole collapsed onto the road in {loc}, {dist}; immediate power shutdown is required."),
    (True, "High-tension power line snapped near {loc} school in {dist}, sparking on the wet road.",
     "Downed Electric Pole / Live Wire", "CRITICAL", "A high-tension power line snapped near a school in {loc}, {dist}, sparking on the wet road."),

    # --- Coastal Surge (kadal kshobham) ---
    (False, "{loc} kadaltheerathu shaktamaya kadal kshobham, thiramaalakal veedukalilekku adichu kerunnu.",
     "Coastal Surge", "HIGH", "Severe coastal surge and high waves are crashing into houses along the {loc} coast in {dist}."),
    (False, "{loc} തീരദേശത്ത് കടലാക്രമണം രൂക്ഷമായി, മത്സ്യത്തൊഴിലാളികളുടെ വീടുകൾ തകർന്നു.",
     "Coastal Surge", "HIGH", "Intense coastal surge and sea erosion in {loc}, {dist}, have damaged fishermen's houses."),
    (True, "Rough sea and coastal flooding reported along {loc} beach road in {dist}, sea wall breached.",
     "Coastal Surge", "HIGH", "Rough seas breached the seawall in {loc}, {dist}, causing coastal flooding along the beach road."),

    # --- Dam Release ---
    (False, "{loc} dam shutters thurannathinal puzhayil vellam pettennu uyarunnu, theerathullavarkku alert venam.",
     "Dam Release", "HIGH", "Dam shutter openings near {loc} in {dist} are causing river water levels to rise rapidly; riverside residents need alerts."),
    (False, "{loc} ഡാമിന്റെ ഷട്ടറുകൾ ഉയർത്തിയതിനാൽ താഴ്ന്ന പ്രദേശങ്ങളിൽ വെള്ളം കയറാൻ സാധ്യതയുണ്ട്.",
     "Dam Release", "MODERATE", "Opening of dam shutters near {loc} in {dist} may cause flooding in downstream low-lying areas."),
    (True, "Spillway gates opened at {loc} reservoir in {dist}; downstream bridges getting submerged.",
     "Dam Release", "HIGH", "Spillway release from {loc} reservoir in {dist} is submerging downstream bridges."),

    # --- Building Collapse (madaveenu / building idinju) ---
    (False, "{loc} market aduthulla pazhaya building idinju veenu, ullil aalukal kudungiyittundennu samshayam.",
     "Building Collapse", "CRITICAL", "An old building collapsed near {loc} market in {dist}, with people suspected trapped inside."),
    (False, "{loc_ile} oru veedinte madaveenu chumar thakarnnu, aarkkum parikkilla.",
     "Building Collapse", "MODERATE", "A compound and house wall collapsed due to rain in {loc}, {dist}, with no injuries reported."),

    # --- Medical Emergency ---
    (False, "{loc_il} vellam keriyathinal dialysis patient-ine hospitalil ethikkan pattunilla, boat rescue venam.",
     "Medical Emergency", "CRITICAL", "Flooding in {loc}, {dist}, has stranded a dialysis patient who needs urgent boat evacuation to a hospital."),
    (False, "{loc_ile} garbhiniyaya sthreeye hospitalil kondupovan vazhiyilla, roadil mannu veenu block aanu.",
     "Medical Emergency", "CRITICAL", "A pregnant woman in {loc}, {dist}, cannot reach the hospital because a mudslide has blocked the road."),

    # --- Heavy Rainfall ---
    (False, "{loc} bhagathu rathri muthal nalla mazhayum kaattum aanu, ithuvare kuzhappangal onnum illa.",
     "Heavy Rainfall", "LOW", "Continuous heavy rain and wind reported in {loc}, {dist}, since last night, with no damage so far."),
    (False, "{loc} മേഖലയിൽ ശക്തമായ മഴ തുടരുന്നു, തോടുകളിൽ വെള്ളം ഉയരുന്നുണ്ട്.",
     "Heavy Rainfall", "MODERATE", "Heavy rainfall continues in the {loc} area of {dist}, with water levels rising in local streams.")
]

LATIN_PREFIXES = [
    "", "", "",
    "Urgent help! ",
    "Please alert KSDMA: ",
    "Ward 4il ninnum: ",
    "2 manikkoor aayi nalla mazha peyyunnu, ",
    "Sir, ",
    "Emergency report: ",
    "Control room-lekku ariyikkan: ",
    "Ravile muthal shaktamaya kaattum mazhayum aanu, ",
]

LATIN_SUFFIXES = [
    "", "", "",
    " Pettennu rescue team ayakkanam.",
    " Police-um fire force-um varanam.",
    " Vandi onnum pokan pattunilla.",
    " Aarkkum parikkilla.",
    " Please respond immediately.",
    " KSEB-ye ariyichittund pakshe aarum vannilla.",
]

# 24 Unique "Unknown" Location Edge Cases (for both SFT and DPO anti-hallucination pairs)
UNKNOWN_EDGE_CASES = [
    ("Njangalude wardil rathri muthal bhayankara mazhayum kaattum aanu, roadil maram veenu kidakkunnu.",
     "Unknown", "Unknown", "Road Blockage", "MODERATE",
     "Citizen reports heavy rain, strong winds, and a fallen tree blocking a local ward road; district and town not specified."),
    ("Ivde puzha niranju veettil vellam keri thudangi, pettennu aarelum boat konduvarumo?",
     "Unknown", "Unknown", "Flood", "HIGH",
     "Citizen reports an overflowing river flooding their house and requests urgent boat rescue; location omitted."),
    ("Highway-il mannidichil undayi vandi okke block aayi kidakkunnu, police varanam.",
     "Unknown", "Highway", "Landslide", "HIGH",
     "A mudslide has blocked vehicles along a highway; exact district and town were not provided."),
    ("മഴ കാരണം വീടിന്റെ മതിൽ ഇടിഞ്ഞു വീണു, ആർക്കും പരിക്കില്ല.",
     "Unknown", "Unknown", "Building Collapse", "LOW",
     "A compound wall collapsed due to rain with no injuries reported; location not mentioned."),
    ("Electric post odinju roadil kidakkunnu, live wire aanu, pettennu current off cheyyanam!",
     "Unknown", "Unknown", "Downed Electric Pole / Live Wire", "CRITICAL",
     "A snapped electric pole with a live wire is lying on a road requiring immediate power cutoff; location omitted."),
    ("Kadaltheerathu thiramaalakal veedukalilekku adichu kerunnu, kuttikale maattanam.",
     "Unknown", "Unknown", "Coastal Surge", "HIGH",
     "High coastal waves are entering houses and children need evacuation; specific coast or district not stated."),
    ("Dam shutters thurannu ennu kelkkunnu, puzhayil vellam koodunnu, sathyamano?",
     "Unknown", "Unknown", "Dam Release", "MODERATE",
     "Caller reports rising river water suspected from dam shutter openings; specific dam and district not named."),
    ("Ambulance-il patient und, pakshe munnil valiya vellakkettu karanam pokan pattunilla.",
     "Unknown", "Unknown", "Medical Emergency", "CRITICAL",
     "An ambulance carrying a patient is stranded by severe waterlogging; exact location not provided."),
    ("Malayoram bhagathu valiya shabdathode urulpottal undayi, mobile network poyi.",
     "Unknown", "Unknown", "Landslide", "CRITICAL",
     "A loud landslide occurred in a hilly area with failing mobile connectivity; specific village and district omitted."),
    ("Nalla mazha peythathu karanam krishi bhoomi full vellathil aayi.",
     "Unknown", "Unknown", "Flood", "LOW",
     "Heavy rainfall has submerged agricultural land; specific district and panchayat not mentioned."),
    ("കറന്റ് കമ്പി പൊട്ടി വെള്ളത്തിൽ വീണുകിടക്കുന്നു, ആരും അങ്ങോട്ട് പോകാതെ നോക്കണം.",
     "Unknown", "Unknown", "Downed Electric Pole / Live Wire", "CRITICAL",
     "A snapped electrical wire is submerged in water, posing a severe hazard; location details were omitted."),
    ("Bridge-nte mukaliloode vellam ozhukunnu, bus service nirthi vechu.",
     "Unknown", "Unknown", "Flash Flood", "HIGH",
     "Water is overflowing across a bridge, halting bus services; specific bridge and district not identified."),
    ("Pazhaya building-nte terrace idinju veenu, thazhe kadayil aalukal undayirunnu.",
     "Unknown", "Unknown", "Building Collapse", "CRITICAL",
     "The roof of an old building collapsed over an occupied shop below; exact location not mentioned."),
    ("Ghat roadil rantu idathu mannu idinju, rathri yathra cheyyunnavar kudungi.",
     "Unknown", "Ghat Road", "Landslide", "HIGH",
     "Mudslides at two spots on a ghat road have stranded night travelers; specific district not named."),
    ("Innale rathri muthal non-stop mazha aanu, kaattum und, vere kuzhappam illa.",
     "Unknown", "Unknown", "Heavy Rainfall", "LOW",
     "Non-stop rain and wind reported since last night with no damage so far; location not stated."),
    ("പ്രായമായ അമ്മയ്ക്ക് നെഞ്ചുവേദനയാണ്, വീടിന് ചുറ്റും വെള്ളമായതിനാൽ ആശുപത്രിയിൽ കൊണ്ടുപോകാൻ പറ്റുന്നില്ല.",
     "Unknown", "Unknown", "Medical Emergency", "CRITICAL",
     "An elderly mother experiencing chest pain cannot be taken to a hospital due to floodwater surrounding the house; location omitted."),
    ("Railway track-ilekku maram veenu kidakkunnu, train varunna samayam aayi!",
     "Unknown", "Railway Track", "Road Blockage", "CRITICAL",
     "A tree has fallen onto a railway track right before a scheduled train arrival; exact station or district not specified."),
    ("Madaveenu thottadutha kinattilekku mannu irangi, kudivellam mutti.",
     "Unknown", "Unknown", "Landslide", "MODERATE",
     "Soil and wall collapse contaminated a nearby well, disrupting drinking water; location not provided."),
    ("School ground full vellathil aayi, kuttikale veettil vidan vandi varan pattunnilla.",
     "Unknown", "School Ground", "Flood", "MODERATE",
     "A school ground is completely flooded and vehicles cannot reach to pick up children; district not mentioned."),
    ("Puzhayude theerathulla compound wall idinju ozhuki poyi.",
     "Unknown", "Unknown", "Building Collapse", "MODERATE",
     "A riverside compound wall collapsed and washed away; specific river and district omitted."),
    ("നല്ല കാറ്റും മഴയും കാരണം തെങ്ങ് വീണ് വീടിന്റെ ഷീറ്റ് തകർന്നു.",
     "Unknown", "Unknown", "Building Collapse", "MODERATE",
     "Strong wind and rain toppled a coconut tree onto a house, damaging its roof sheets; location omitted."),
    ("Colony roadil vellam keri, elderly couple ottappettu kidakkunnu.",
     "Unknown", "Unknown", "Flood", "HIGH",
     "Floodwater entered a colony road, isolating an elderly couple; district and town not specified."),
    ("Transformer-nte aduthu theepori parakkunnu, maram kambi-yil mutti nilkkunnu.",
     "Unknown", "Unknown", "Downed Electric Pole / Live Wire", "HIGH",
     "Sparks are flying near a transformer where a tree branch is touching power lines; location omitted."),
    ("Malavellappachil karanam cheriya palam thakarnnu, 30 kudumbangal ottappettu.",
     "Unknown", "Unknown", "Flash Flood", "CRITICAL",
     "Flash flooding destroyed a small bridge, isolating 30 families; specific panchayat and district not provided.")
]

def generate_unique_sft_items(target_count=650, seed=42):
    random.seed(seed)
    seen_texts = set()
    items = []

    # 1. Add 18 Unknown edge cases to SFT (keep 6 for DPO-only generalization)
    for text, dist, loc, hazard, urgency, summary in UNKNOWN_EDGE_CASES[:18]:
        seen_texts.add(text.strip())
        out_obj = {
            "district": dist,
            "panchayat_or_location": loc,
            "hazard_type": hazard,
            "urgency": urgency,
            "english_summary": summary
        }
        items.append((text, out_obj))

    # 2. Generate balanced items across all 14 districts
    idx = 0
    attempts = 0
    while len(items) < target_count and attempts < target_count * 25:
        attempts += 1
        dist = ALL_14_DISTRICTS[idx % len(ALL_14_DISTRICTS)]
        loc = random.choice(KERALA_LOCATIONS[dist])
        inf = inflect_loc(loc)

        _, tmpl, hazard, urgency, sum_tmpl = random.choice(TEMPLATES)
        core = tmpl.format(dist=dist, **inf)

        is_ml = any("\u0d00" <= c <= "\u0d7f" for c in core)
        if is_ml:
            prefix = random.choice(["", "", "ദയവായി ശ്രദ്ധിക്കുക: ", "അടിയന്തര സഹായം വേണം: "])
            suffix = random.choice(["", "", " എത്രയും പെട്ടെന്ന് സഹായം എത്തിക്കണം."])
        else:
            prefix = random.choice(LATIN_PREFIXES)
            suffix = random.choice(LATIN_SUFFIXES)

        text = f"{prefix}{core}{suffix}".strip()
        if not is_ml and random.random() < 0.25:
            text = text.lower()

        if text in seen_texts:
            continue
        seen_texts.add(text)
        idx += 1

        out_obj = {
            "district": dist,
            "panchayat_or_location": loc,
            "hazard_type": hazard,
            "urgency": urgency,
            "english_summary": sum_tmpl.format(loc=loc, dist=dist)
        }
        items.append((text, out_obj))

    return items, seen_texts

def make_rejected_response(user_text: str, chosen_obj: dict, mode: str) -> str:
    """Constructs realistic negative completions for DPO alignment."""
    clean_json = json.dumps(chosen_obj, ensure_ascii=False)

    if mode == "markdown_wrap":
        return f"Here is the extracted JSON triage report:\n```json\n{clean_json}\n```"

    if mode == "hallucinate_unknown":
        bad = dict(chosen_obj)
        bad["district"] = random.choice(["Idukki", "Wayanad", "Ernakulam", "Thiruvananthapuram"])
        if bad["panchayat_or_location"] == "Unknown":
            bad["panchayat_or_location"] = "Munnar"
        return json.dumps(bad, ensure_ascii=False)

    if mode == "v1_unknown_new_districts":
        # Penalizes old v1 behavior of marking Thrissur/Kannur/Palakkad/Kollam/Malappuram/Kasaragod as Unknown
        bad = dict(chosen_obj)
        bad["district"] = "Unknown"
        return json.dumps(bad, ensure_ascii=False)

    if mode == "under_escalate_urgency":
        bad = dict(chosen_obj)
        bad["urgency"] = "LOW" if chosen_obj["urgency"] == "CRITICAL" else "MODERATE"
        return json.dumps(bad, ensure_ascii=False)

    return f"```json\n{clean_json}\n```"

def generate_dpo_pairs(existing_texts: set, target_dpo=150, seed=99):
    random.seed(seed)
    dpo_rows = []
    newly_added_districts = ["Thrissur", "Kannur", "Palakkad", "Kollam", "Malappuram", "Kasaragod"]

    # A. 24 DPO pairs specifically targeting "Unknown" location anti-hallucination
    for text, dist, loc, hazard, urgency, summary in UNKNOWN_EDGE_CASES:
        chosen_obj = {
            "district": dist,
            "panchayat_or_location": loc,
            "hazard_type": hazard,
            "urgency": urgency,
            "english_summary": summary
        }
        mode = random.choice(["hallucinate_unknown", "hallucinate_unknown", "markdown_wrap"])
        dpo_rows.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text}
            ],
            "chosen": [{"role": "assistant", "content": json.dumps(chosen_obj, ensure_ascii=False)}],
            "rejected": [{"role": "assistant", "content": make_rejected_response(text, chosen_obj, mode)}]
        })

    # B. Remaining 126 DPO pairs across all 14 districts (heavy focus on implicit districts & formatting)
    idx = 0
    attempts = 0
    while len(dpo_rows) < target_dpo and attempts < target_dpo * 30:
        attempts += 1
        # 60% weight on the 6 newly expanded districts so the adapter unlearns v1's "Unknown" bias
        if idx % 5 < 3:
            dist = newly_added_districts[idx % len(newly_added_districts)]
        else:
            dist = ALL_14_DISTRICTS[idx % len(ALL_14_DISTRICTS)]

        loc = random.choice(KERALA_LOCATIONS[dist])
        inf = inflect_loc(loc)
        _, tmpl, hazard, urgency, sum_tmpl = random.choice(TEMPLATES)
        core = tmpl.format(dist=dist, **inf)

        is_ml = any("\u0d00" <= c <= "\u0d7f" for c in core)
        prefix = "" if is_ml else random.choice(["", "Urgent: ", "Ward member report: ", "Help needed - "])
        text = f"{prefix}{core}".strip()

        if text in existing_texts:
            continue
        existing_texts.add(text)
        idx += 1

        chosen_obj = {
            "district": dist,
            "panchayat_or_location": loc,
            "hazard_type": hazard,
            "urgency": urgency,
            "english_summary": sum_tmpl.format(loc=loc, dist=dist)
        }

        if dist in newly_added_districts and random.random() < 0.45:
            mode = "v1_unknown_new_districts"
        elif urgency in ("CRITICAL", "HIGH") and random.random() < 0.35:
            mode = "under_escalate_urgency"
        else:
            mode = "markdown_wrap"

        dpo_rows.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text}
            ],
            "chosen": [{"role": "assistant", "content": json.dumps(chosen_obj, ensure_ascii=False)}],
            "rejected": [{"role": "assistant", "content": make_rejected_response(text, chosen_obj, mode)}]
        })

    return dpo_rows

def build_all_datasets(out_dir="/content/ksdma_800_datasets"):
    sft_items, used_texts = generate_unique_sft_items(target_count=650, seed=42)
    dpo_items = generate_dpo_pairs(used_texts, target_dpo=150, seed=99)

    random.seed(42)
    random.shuffle(sft_items)
    random.shuffle(dpo_items)

    sft_formatted = [
        {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": inp},
                {"role": "assistant", "content": json.dumps(out_obj, ensure_ascii=False)}
            ]
        }
        for inp, out_obj in sft_items
    ]

    # Exact 600 Train / 50 Val SFT split + 135 Train / 15 Val DPO split = 800 total
    sft_ds = DatasetDict({
        "train": Dataset.from_list(sft_formatted[:600]),
        "validation": Dataset.from_list(sft_formatted[600:650]),
    })
    dpo_ds = DatasetDict({
        "train": Dataset.from_list(dpo_items[:135]),
        "validation": Dataset.from_list(dpo_items[135:150]),
    })

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    sft_ds.save_to_disk(f"{out_dir}/sft")
    dpo_ds.save_to_disk(f"{out_dir}/dpo")

    print(f"Saved SFT Dataset: {len(sft_ds['train'])} train / {len(sft_ds['validation'])} val")
    print(f"Saved DPO Dataset: {len(dpo_ds['train'])} train / {len(dpo_ds['validation'])} val")
    print(f"Total Records: {len(sft_ds['train']) + len(sft_ds['validation']) + len(dpo_ds['train']) + len(dpo_ds['validation'])}")

if __name__ == "__main__":
    build_all_datasets()
