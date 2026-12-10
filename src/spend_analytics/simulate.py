"""A simulated set of purchase-order lines with a known answer key.

Everything here is made up: the company, the vendors and their names, the items and every figure. The point
of simulating is that the truth is known. Each line records which vendor really supplied it, its real
category, whether it was bought off-contract and how much of its price is an injected premium, so the
clean-up, the classifier and the price and contract checks can be scored against the truth instead of
against an impression.

What makes the data awkward on purpose:

* vendor names are typed many ways (case, legal suffixes, abbreviations, typos, branch notes, truncation),
  some distinct vendors share a name root, and a few differ by a single letter;
* a vendor does not give the category away: one in four sells in two subcategories, six broad-line
  distributors sell across eleven, and new vendors appear in the months the classifier is tested on;
* line descriptions are abbreviated, mistyped, padded with order boilerplate, cut off, or reduced to a word
  or two ("tape", "freight charges") that fits several subcategories, and a few per cent say nothing useful
  ("misc supplies"); some items and phrasings appear only late in the period;
* about 3% of the category labels on the labelled lines are wrong;
* prices drift upward for everyone, raw-material prices step up with the market, and a few lines are keyed
  in the wrong unit of measure. None of these is a vendor charging a premium.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import SpendData, validate_data
from .taxonomy import PARENT, TAXONOMY

BUSINESS_UNITS = ["North Plant", "South Plant", "Distribution Center", "Service Parts", "Corporate"]
SITES = {"North Plant": ["North Plant 1", "North Plant 2"], "South Plant": ["South Plant"],
         "Distribution Center": ["East DC", "West DC"], "Service Parts": ["Service Depot"], "Corporate": ["Head Office"]}
BU_WEIGHTS = {
    "MRO": [0.38, 0.34, 0.10, 0.15, 0.03], "Packaging": [0.20, 0.20, 0.45, 0.14, 0.01], "Raw Materials": [0.52, 0.45, 0.0, 0.03, 0.0],
    "IT": [0.15, 0.12, 0.10, 0.08, 0.55], "Facilities": [0.27, 0.25, 0.20, 0.10, 0.18],
    "Freight & Logistics": [0.20, 0.18, 0.47, 0.13, 0.02], "Professional Services": [0.12, 0.10, 0.08, 0.05, 0.65],
    "Office & Admin": [0.15, 0.13, 0.12, 0.10, 0.50],
}

# subcategory: (share of lines, typical line amount in dollars, words used in vendor names)
LEAF_SPEC = {
    "Bearings & Power Transmission": (4.0, 420, ["Bearing & Drive", "Power Transmission", "Industrial Supply"]),
    "Fasteners": (4.5, 260, ["Fastener", "Bolt & Screw", "Industrial Supply"]),
    "Electrical Supplies": (4.0, 480, ["Electric Supply", "Controls", "Automation"]),
    "Cutting Tools & Abrasives": (4.0, 520, ["Tool & Abrasive", "Tooling", "Cutting Tools"]),
    "Safety & PPE": (3.5, 240, ["Safety Products", "Safety Supply", "Industrial Supply"]),
    "Lubricants & Chemicals": (3.0, 900, ["Lubricants", "Oil & Chemical", "Industrial Supply"]),
    "Corrugated Boxes": (3.5, 2400, ["Packaging", "Box & Container", "Corrugated"]),
    "Stretch Film & Tape": (3.0, 1500, ["Packaging Supply", "Film & Tape", "Packaging"]),
    "Labels": (2.5, 800, ["Label", "Label & Print", "Packaging"]),
    "Pallets & Crates": (3.0, 2800, ["Pallet", "Pallet & Crate", "Wood Products"]),
    "Steel": (3.5, 21000, ["Steel", "Metals", "Steel Service"]),
    "Aluminum": (2.5, 17000, ["Aluminum", "Metals", "Alloys"]),
    "Resins & Plastics": (3.0, 15000, ["Polymers", "Plastics", "Resin"]),
    "IT Hardware": (2.5, 2600, ["Technologies", "Computer Systems", "Technology"]),
    "Software & Subscriptions": (1.5, 9000, ["Software", "Systems", "Cloud"]),
    "Telecom": (1.5, 1800, ["Communications", "Telecom", "Networks"]),
    "IT Services": (1.5, 6500, ["IT Services", "Technology Solutions", "Systems"]),
    "Janitorial Supplies": (3.0, 300, ["Janitorial Supply", "Paper & Supply", "Sanitary Supply"]),
    "Building Services": (2.0, 2400, ["Building Services", "Landscaping", "Property Services"]),
    "HVAC & Building Repair": (2.0, 3200, ["Mechanical", "Heating & Cooling", "Building Maintenance"]),
    "Utilities": (1.5, 14000, ["Energy", "Power & Light", "Water Authority"]),
    "Security": (1.0, 4000, ["Security", "Protective Services", "Alarm"]),
    "Waste & Recycling": (1.5, 900, ["Waste Services", "Recycling", "Environmental"]),
    "Truckload": (4.0, 2100, ["Trucking", "Freight Lines", "Transport"]),
    "LTL": (4.0, 520, ["Freight Lines", "Motor Freight", "Freightways"]),
    "Parcel": (3.0, 350, ["Express", "Courier", "Parcel Service"]),
    "Ocean & Air": (1.5, 6500, ["Global Logistics", "Forwarding", "Shipping"]),
    "Warehousing": (1.5, 7500, ["Warehousing", "Logistics", "Distribution"]),
    "Legal": (1.0, 8500, ["Law Group", "Legal Partners", "Associates"]),
    "Consulting": (1.0, 22000, ["Consulting", "Advisory Group", "Partners"]),
    "Temporary Labor": (3.0, 5200, ["Staffing", "Workforce Solutions", "Personnel"]),
    "Audit & Tax": (0.5, 15000, ["Accounting", "CPA Group", "Tax & Audit"]),
    "Office Supplies": (3.0, 170, ["Office Products", "Office Supply", "Stationers"]),
    "Print & Marketing": (1.5, 2600, ["Printing", "Creative", "Marketing Group"]),
    "Travel & Events": (2.0, 700, ["Travel", "Hospitality", "Event Services"]),
}

# Item-based subcategories: (product, unit of measure, lowest and highest base price, specifications).
# One item is one product in one specification. The last product of each list only appears late in the period.
PRODUCTS = {
    "Bearings & Power Transmission": [
        ("deep groove ball bearing", "EA", 4, 28, ["6203-2RS", "6204-ZZ", "6205-2RS", "6306-2RS"]),
        ("tapered roller bearing", "EA", 14, 60, ["30205", "32008"]),
        ("pillow block bearing", "EA", 22, 85, ["UCP205", "UCP207"]),
        ("V-belt", "EA", 6, 30, ["A42", "B55", "3VX400"]),
        ("roller chain", "BX", 25, 90, ["#40 10ft", "#60 10ft"]),
        ("jaw coupling", "EA", 12, 70, ["L075", "L100"]),
        ("timing belt", "EA", 9, 45, ["HTD 5M-450", "XL-210"])],
    "Fasteners": [
        ("hex cap screw", "BX", 8, 45, ["M8x40 zinc", "M10x60 gr 8.8", "1/2-13x2 gr 5"]),
        ("socket head cap screw", "BX", 9, 40, ["M6x20", "M8x25"]),
        ("flat washer", "BX", 4, 18, ["M8", "1/2in"]),
        ("hex nut", "BX", 5, 22, ["M10", "3/8-16"]),
        ("threaded rod", "EA", 4, 20, ["M12x1m", "3/8-16x6ft"]),
        ("wedge anchor bolt", "BX", 18, 60, ["1/2x4"]),
        ("blind rivet", "BX", 7, 30, ["3/16 aluminum"])],
    "Electrical Supplies": [
        ("circuit breaker", "EA", 12, 140, ["20A 1 pole", "30A 3 pole"]),
        ("contactor", "EA", 30, 160, ["24VDC 9A", "120VAC 18A"]),
        ("proximity sensor", "EA", 25, 95, ["M18 PNP", "M12 NPN"]),
        ("copper wire THHN", "RL", 60, 220, ["12 AWG 500ft", "10 AWG 500ft"]),
        ("fuse", "BX", 15, 70, ["10A class CC", "30A class J"]),
        ("terminal block", "BX", 12, 55, ["DIN rail 20A"]),
        ("control relay", "EA", 8, 40, ["24VDC DPDT"]),
        ("electrical tape", "RL", 2, 8, ["3/4in black"]),
        ("control cable", "RL", 80, 240, ["18 AWG 4 conductor 500ft"]),
        ("LED pilot light", "EA", 6, 25, ["22mm green"])],
    "Cutting Tools & Abrasives": [
        ("carbide end mill", "EA", 18, 95, ["1/2in 4 flute", "10mm 3 flute"]),
        ("drill bit HSS", "EA", 3, 22, ["1/4in", "8mm"]),
        ("carbide insert", "BX", 60, 180, ["CNMG 432", "TNMG 332"]),
        ("grinding wheel", "EA", 9, 48, ["7in x 1/4", "4-1/2in"]),
        ("flap disc", "EA", 3, 12, ["4-1/2in 80 grit", "4-1/2in 120 grit"]),
        ("band saw blade", "EA", 28, 90, ["93in bi-metal"]),
        ("spiral tap", "EA", 9, 38, ["M8x1.25"])],
    "Safety & PPE": [
        ("nitrile gloves", "BX", 8, 22, ["large box of 100", "medium box of 100"]),
        ("safety glasses", "EA", 2, 12, ["clear lens", "tinted lens"]),
        ("hard hat", "EA", 9, 30, ["white vented"]),
        ("ear plugs", "BX", 18, 45, ["foam box of 200"]),
        ("hi-vis safety vest", "EA", 5, 18, ["class 2 XL"]),
        ("respirator cartridge", "PK", 12, 40, ["organic vapor pair"]),
        ("cut resistant gloves", "PR", 6, 20, ["A4 size 9"]),
        ("face shield", "EA", 8, 28, ["clear visor"])],
    "Lubricants & Chemicals": [
        ("hydraulic oil", "DR", 420, 900, ["ISO 46 55 gal"]),
        ("hydraulic oil", "PL", 55, 120, ["ISO 32 5 gal"]),
        ("gear oil", "PL", 70, 160, ["ISO 220 5 gal"]),
        ("grease cartridge", "CS", 35, 90, ["EP2 case of 10"]),
        ("cutting fluid", "PL", 80, 190, ["semi-synthetic 5 gal"]),
        ("degreaser", "GL", 12, 40, ["heavy duty 1 gal"]),
        ("penetrating oil", "CS", 40, 95, ["aerosol case of 12"]),
        ("way lube", "PL", 75, 150, ["ISO 68 5 gal"])],
    "Corrugated Boxes": [
        ("corrugated box RSC", "BD", 18, 70, ["12x12x12", "18x12x10", "24x18x12", "16x16x16"]),
        ("double wall corrugated box", "BD", 40, 120, ["24x24x24", "36x24x24"]),
        ("corrugated pad", "BD", 10, 35, ["40x48"]),
        ("die cut mailer box", "BD", 22, 70, ["10x8x4", "12x9x3"]),
        ("corrugated divider set", "BD", 15, 45, ["12 cell"])],
    "Stretch Film & Tape": [
        ("stretch film", "CS", 38, 85, ["18in 80 gauge case of 4", "machine 20in 63 gauge"]),
        ("carton sealing tape", "CS", 45, 110, ["2in clear case of 36", "3in tan case of 24"]),
        ("polyester strapping", "CL", 60, 140, ["1/2in coil"]),
        ("bubble wrap", "RL", 25, 70, ["3/16 48in roll"]),
        ("shrink film", "RL", 55, 130, ["18in centerfold 75 gauge"]),
        ("filament tape", "CS", 60, 120, ["1in case of 36"])],
    "Labels": [
        ("thermal transfer label", "CS", 40, 110, ["4x6 case of 4 rolls", "4x2 case of 8 rolls"]),
        ("shipping label direct thermal", "CS", 35, 95, ["4x6 fanfold"]),
        ("barcode label", "RL", 12, 40, ["2x1 polyester"]),
        ("thermal ribbon", "CS", 50, 140, ["wax 4.33in case of 24", "resin 4in case of 12"]),
        ("hazard warning label", "RL", 18, 60, ["GHS 4x4"]),
        ("inventory tag", "BX", 15, 45, ["wire tie box of 1000"])],
    "Pallets & Crates": [
        ("wood pallet", "EA", 9, 22, ["48x40 GMA grade A", "48x40 GMA grade B"]),
        ("heat treated pallet", "EA", 12, 28, ["48x40 ISPM-15"]),
        ("plastic pallet", "EA", 45, 110, ["48x40 nestable"]),
        ("wooden shipping crate", "EA", 80, 240, ["48x40x36"]),
        ("pallet collar", "EA", 14, 40, ["48x40 hinged"])],
    "Steel": [
        ("hot rolled steel sheet", "CWT", 45, 70, ["10 ga 48x120", "7 ga 60x120"]),
        ("cold rolled steel coil", "CWT", 50, 80, ["16 ga", "20 ga"]),
        ("steel bar 1018", "CWT", 55, 95, ["1in round", "2in round"]),
        ("steel plate A36", "CWT", 48, 78, ["1/2in", "1in"]),
        ("steel tube", "CWT", 60, 105, ["2in square 11 ga"]),
        ("galvanized steel sheet", "CWT", 58, 92, ["14 ga G90"])],
    "Aluminum": [
        ("aluminum sheet 5052", "CWT", 190, 290, [".125 48x96", ".090 48x96"]),
        ("aluminum extrusion 6061", "CWT", 210, 330, ["T6 angle 2x2", "T6 channel"]),
        ("aluminum bar 6061", "CWT", 200, 310, ["1in round", "2in flat"]),
        ("aluminum plate 6061", "CWT", 220, 340, ["1/2in"]),
        ("aluminum tread plate", "CWT", 215, 320, ["3003 .125"])],
    "Resins & Plastics": [
        ("polypropylene resin", "CWT", 60, 110, ["homopolymer", "copolymer"]),
        ("HDPE resin pellets", "CWT", 55, 105, ["injection grade", "blow mold grade"]),
        ("ABS resin", "CWT", 95, 170, ["natural"]),
        ("nylon 6/6 resin", "CWT", 150, 260, ["30% glass filled"]),
        ("color masterbatch", "CWT", 180, 400, ["black", "blue"]),
        ("TPE compound", "CWT", 140, 260, ["60A"])],
    "IT Hardware": [
        ("laptop computer", "EA", 850, 1700, ["14in 16GB 512GB", "15in 32GB 1TB"]),
        ("LCD monitor", "EA", 140, 380, ["24in", "27in"]),
        ("docking station", "EA", 120, 280, ["USB-C"]),
        ("keyboard and mouse combo", "EA", 25, 70, ["wireless"]),
        ("network switch", "EA", 280, 1900, ["24 port PoE", "48 port"]),
        ("wireless access point", "EA", 140, 520, ["WiFi 6"]),
        ("handheld barcode scanner", "EA", 180, 650, ["2D cordless"]),
        ("server memory module", "EA", 110, 420, ["32GB DDR4"]),
        ("network patch cable", "EA", 3, 15, ["Cat6 10ft"]),
        ("label printer", "EA", 280, 700, ["thermal 4in"]),
        ("rugged tablet", "EA", 600, 1500, ["10in"])],
    "Janitorial Supplies": [
        ("paper towels", "CS", 28, 70, ["multifold case of 4000", "roll case of 12"]),
        ("trash can liners", "CS", 22, 60, ["55 gal case of 100", "33 gal case of 250"]),
        ("floor cleaner", "GL", 9, 30, ["neutral 1 gal"]),
        ("hand soap refill", "CS", 30, 85, ["foam case of 6"]),
        ("toilet tissue", "CS", 35, 80, ["2 ply case of 96"]),
        ("disinfectant wipes", "CS", 30, 75, ["case of 12 tubs"]),
        ("wet mop head", "EA", 5, 18, ["24 oz cotton"]),
        ("disposable gloves", "BX", 6, 18, ["vinyl box of 100"]),
        ("degreaser cleaner", "GL", 10, 28, ["kitchen 1 gal"]),
        ("glass cleaner", "CS", 25, 60, ["case of 12"])],
    "Office Supplies": [
        ("copy paper", "CS", 32, 60, ["letter 20 lb case", "legal case"]),
        ("toner cartridge", "EA", 60, 190, ["black high yield", "cyan"]),
        ("ballpoint pens", "BX", 4, 16, ["black box of 12", "blue box of 12"]),
        ("file folders", "BX", 9, 28, ["letter manila box of 100"]),
        ("sticky notes", "PK", 6, 20, ["3x3 pack of 12"]),
        ("ring binder", "EA", 3, 12, ["2in white"]),
        ("address labels", "PK", 8, 24, ["1x2-5/8 pack of 750"]),
        ("packing tape", "PK", 8, 22, ["2in pack of 6"]),
        ("shipping labels", "PK", 10, 30, ["laser pack of 100"]),
        ("desk stapler", "EA", 8, 28, ["full strip"])],
}

# Service subcategories: phrasings. {n} a number, {mon} a month, {wk} a week-ending date, {lane} a lane code,
# {yr} a year. The last phrasing of each list only appears late in the period.
PHRASES = {
    "Software & Subscriptions": [
        "ERP software license annual subscription {yr}", "office productivity suite subscription {n} seats",
        "endpoint antivirus license renewal {n} users", "CAD software maintenance renewal", "cloud hosting charges {mon}",
        "SaaS subscription renewal quality management system", "backup software license {n} servers", "cloud storage subscription {n} TB",
        "e-signature subscription annual"],
    "Telecom": [
        "mobile phone plan monthly charges {mon}", "fiber internet circuit 1 Gb monthly", "SIP trunk voice service {mon}",
        "wireless plan {n} lines", "conference bridge service", "MPLS network circuit plant link", "satellite internet backup service"],
    "IT Services": [
        "helpdesk managed services {mon}", "network installation labor {n} hours", "ERP implementation consulting hours",
        "cybersecurity assessment and penetration test", "data cabling install {n} drops", "IT support on site technician",
        "server migration project services", "laptop repair service", "printer maintenance contract {mon}",
        "cloud migration services phase {n}"],
    "Building Services": [
        "janitorial service monthly contract {mon}", "landscaping and lawn care {mon}", "snow removal plow and salt",
        "pest control quarterly service", "window cleaning exterior", "parking lot sweeping", "floor stripping and waxing service"],
    "HVAC & Building Repair": [
        "HVAC preventive maintenance quarterly", "rooftop unit repair compressor replacement", "HVAC air filter replacement service",
        "plumbing repair restroom", "roof leak repair", "electrical repair labor lighting", "dock door repair spring replacement",
        "fire sprinkler inspection annual", "boiler tune up and inspection"],
    "Utilities": [
        "electricity service {mon} {n} kWh", "natural gas service {mon}", "water and sewer charges {mon}",
        "electric utility demand charge", "stormwater fee", "energy audit and rebate study", "renewable energy credit purchase"],
    "Security": [
        "guard service week ending {wk}", "alarm monitoring quarterly", "access control badge system maintenance",
        "CCTV camera installation {n} cameras", "security patrol nights", "visitor management system service"],
    "Waste & Recycling": [
        "dumpster pull 30 yd roll off", "scrap metal hauling", "hazardous waste disposal {n} drums", "cardboard recycling pickup",
        "waste oil removal", "compactor rental and haul", "equipment rental dumpster {n} days", "pallet recycling pickup"],
    "Truckload": [
        "FTL dry van {lane}", "truckload freight {lane} load {n}", "flatbed shipment {lane}", "full truckload fuel surcharge",
        "dedicated truck {lane} weekly", "freight charges {lane}", "truckload refrigerated van {lane}"],
    "LTL": [
        "LTL freight class 70 {n} pallets {lane}", "less than truckload shipment pro {n}", "LTL liftgate delivery accessorial",
        "LTL freight class 85 {lane}", "LTL residential delivery fee", "freight charges pro {n}", "LTL volume quote {n} skids {lane}"],
    "Parcel": [
        "parcel ground shipping weekly invoice {wk}", "small package express shipment", "overnight courier letter",
        "parcel shipping account {mon}", "ground shipping residential surcharge", "same day courier delivery"],
    "Ocean & Air": [
        "ocean freight 40 ft container {lane}", "air freight shipment {n} kg", "customs brokerage entry fee",
        "drayage port to warehouse container", "ocean freight LCL {n} cbm", "import duty and customs clearance",
        "air freight expedite charter"],
    "Warehousing": [
        "pallet storage monthly {mon} {n} pallets", "3PL handling in and out charges", "cross dock fee {n} pallets",
        "warehousing overflow storage", "pick and pack fulfillment fees {mon}", "bonded warehouse storage"],
    "Legal": [
        "legal services contract review", "outside counsel monthly retainer {mon}", "patent filing and prosecution",
        "employment law advice", "litigation support attorney fees", "trademark registration legal fees"],
    "Consulting": [
        "management consulting lean project phase {n}", "engineering consulting plant layout study",
        "market study and strategy advisory", "process improvement consulting {n} days", "supply chain assessment consulting",
        "IT strategy consulting", "safety audit and compliance consulting", "sustainability advisory project"],
    "Temporary Labor": [
        "temp labor assemblers week ending {wk}", "contract labor forklift operator {n} hours",
        "staffing agency warehouse associates week ending {wk}", "temporary labor machine operators {n} hrs",
        "temp to hire conversion fee", "contract labor maintenance technician {n} hours"],
    "Audit & Tax": [
        "annual financial audit fee {yr}", "tax preparation and filing", "bookkeeping and accounting services {mon}",
        "sales tax compliance review", "401k plan audit", "transfer pricing study accounting"],
    "Print & Marketing": [
        "trade show booth graphics", "brochure printing {n} copies", "website design and hosting", "advertising trade magazine",
        "printing business cards and letterhead", "promotional banner and signage", "printing product labels artwork setup",
        "product video production"],
    "Travel & Events": [
        "airfare sales trip", "hotel lodging {n} nights", "car rental {n} days", "catering for customer event",
        "flight and lodging trade show", "employee travel reimbursement", "conference registration fees"],
}

# How people shorten words when they type a line description.
DESCRIPTION_ABBREVIATIONS = {
    "bearing": ["brg"], "groove": ["grv"], "tapered": ["tpr"], "roller": ["rlr"], "block": ["blk"], "coupling": ["cplg"],
    "timing": ["tmg"], "screw": ["scr"], "socket": ["skt"], "washer": ["wshr"], "threaded": ["thrd"], "anchor": ["anch"],
    "circuit": ["ckt"], "breaker": ["brkr"], "contactor": ["cntctr"], "proximity": ["prox"], "sensor": ["snsr"], "copper": ["cu"],
    "terminal": ["term"], "control": ["ctrl"], "carbide": ["carb"], "grinding": ["grind"], "wheel": ["whl"], "blade": ["bld"],
    "gloves": ["glvs"], "safety": ["sfty"], "glasses": ["glss"], "respirator": ["resp"], "cartridge": ["cart", "ctg"],
    "resistant": ["res"], "hydraulic": ["hyd"], "grease": ["grs"], "cutting": ["cut"], "fluid": ["fld"], "degreaser": ["degrsr"],
    "penetrating": ["pen"], "corrugated": ["corr"], "double": ["dbl"], "mailer": ["mlr"], "stretch": ["str"], "carton": ["ctn"],
    "sealing": ["seal"], "polyester": ["poly"], "strapping": ["strap"], "bubble": ["bbl"], "shrink": ["shrk"], "thermal": ["thrm"],
    "transfer": ["xfer"], "label": ["lbl"], "labels": ["lbls"], "shipping": ["shpg"], "barcode": ["bc"], "ribbon": ["rbn"],
    "hazard": ["haz"], "warning": ["warn"], "pallet": ["plt"], "pallets": ["plts"], "treated": ["trtd"], "plastic": ["plas"],
    "wooden": ["wd"], "wood": ["wd"], "crate": ["crt"], "rolled": ["rld"], "steel": ["stl"], "sheet": ["sht"], "plate": ["plt"],
    "aluminum": ["alum", "al"], "extrusion": ["extr"], "polypropylene": ["pp"], "resin": ["rsn"], "pellets": ["plts"],
    "masterbatch": ["mb"], "laptop": ["lptp"], "computer": ["comp"], "monitor": ["mon"], "docking": ["dock"], "station": ["stn"],
    "keyboard": ["kybd", "kb"], "network": ["ntwk"], "switch": ["sw"], "wireless": ["wrls"], "access": ["acc"], "point": ["pt"],
    "handheld": ["hh"], "scanner": ["scnr"], "server": ["svr"], "memory": ["mem"], "module": ["mod"], "paper": ["ppr"],
    "towels": ["twls"], "liners": ["lnrs"], "cleaner": ["clnr"], "refill": ["rfl"], "tissue": ["tiss"], "disinfectant": ["disinf"],
    "toner": ["tnr"], "ballpoint": ["bp"], "folders": ["fldrs"], "binder": ["bndr"], "address": ["addr"], "software": ["sw", "sftw"],
    "license": ["lic"], "annual": ["ann", "annl"], "subscription": ["subscr", "subs"], "renewal": ["rnwl"], "maintenance": ["maint"],
    "monthly": ["mthly", "mo"], "charges": ["chgs"], "service": ["svc"], "services": ["svcs"], "installation": ["instl", "install"],
    "consulting": ["conslt", "cnsltg"], "assessment": ["assmt"], "technician": ["tech"], "management": ["mgmt"], "contract": ["contr"],
    "quarterly": ["qtrly"], "preventive": ["prev"], "replacement": ["repl"], "repair": ["rpr"], "inspection": ["insp"],
    "electricity": ["elec"], "electrical": ["elec"], "natural": ["nat"], "monitoring": ["mntrg"], "hazardous": ["haz"],
    "disposal": ["disp"], "recycling": ["recyc"], "pickup": ["p/u"], "truckload": ["tl"], "freight": ["frt"], "shipment": ["shpmt"],
    "surcharge": ["surchg"], "delivery": ["dlvry", "del"], "accessorial": ["acc"], "residential": ["resi"], "express": ["exp"],
    "overnight": ["o/n"], "container": ["cntr"], "brokerage": ["brkg"], "customs": ["cstms"], "warehouse": ["whse"],
    "warehousing": ["whsg"], "storage": ["stg"], "handling": ["hndlg"], "legal": ["lgl"], "retainer": ["rtnr"], "attorney": ["atty"],
    "engineering": ["engrg"], "improvement": ["impr"], "temporary": ["temp"], "labor": ["lbr"], "operator": ["oper"],
    "operators": ["opers"], "hours": ["hrs"], "associates": ["assoc"], "financial": ["fin"], "preparation": ["prep"],
    "accounting": ["acctg"], "printing": ["prtg"], "advertising": ["advt"], "airfare": ["air"], "lodging": ["ldg"], "rental": ["rntl"],
    "reimbursement": ["reimb"], "employee": ["emp"], "exterior": ["ext"], "internet": ["inet"], "mobile": ["mob"], "week": ["wk"],
    "ending": ["end"], "ground": ["grnd"], "package": ["pkg"],
}
VAGUE = ["misc supplies", "see attached quote", "services rendered", "invoice {n}", "per agreement", "blanket PO release", "materials",
         "parts per quote {n}", "monthly charge", "as quoted", "see PO text", "open order", "misc charges", "PO {n}"]
BOILERPLATE_BEFORE = ["RUSH ", "blanket order: ", "PO release - ", "per quote {n}: ", "WO#{n} "]
BOILERPLATE_AFTER = [" per quote {n}", " attn receiving", " inv {n}", " - as per contract", " WO {n}", " (blanket)", " 2nd request"]

# Vendor names: a made-up root, a descriptor from the subcategory, a legal suffix.
ROOT_FIRST = ["Puddle", "Wobble", "Crumble", "Dither", "Fumble", "Jumble", "Muddle", "Scuttle", "Tattle", "Waffle", "Twiddle", "Squabble",
              "Pickle", "Noodle", "Mizzle", "Drizzle", "Fiddle", "Rumble", "Tumble", "Bumble", "Whiffle", "Gobble", "Snuffle", "Tootle",
              "Wiggle", "Bobble", "Dabble", "Fizzle", "Giggle", "Hobble", "Jiggle", "Kibble", "Nibble", "Quibble", "Ruffle", "Sizzle",
              "Toggle", "Waddle", "Guzzle", "Bristle"]
ROOT_LAST = ["thwaite", "garth", "combe", "wold", "fen", "mere", "holt", "wick", "stead", "shaw"]
SUFFIXES = ["Inc.", "LLC", "Co.", "Corp.", "Ltd.", ""]
SUFFIX_P = [0.30, 0.25, 0.15, 0.10, 0.05, 0.15]
SUFFIX_FORMS = {"Inc.": ["Inc", "Incorporated", "INC", ""], "LLC": ["L.L.C.", "Llc", "LLC.", ""], "Co.": ["Co", "Company", ""],
                "Corp.": ["Corp", "Corporation", ""], "Ltd.": ["Ltd", "Limited", ""], "": ["Inc", "LLC", "Co"]}
# Shortened descriptor words. Some are on the clean-up's abbreviation list and some are not, as in real data.
VENDOR_ABBREVIATIONS = {
    "Supply": "Sply", "Industrial": "Indl", "Packaging": "Pkgng", "Freight": "Frt", "Logistics": "Logis", "Products": "Prods",
    "Services": "Svcs", "Technologies": "Tech", "Technology": "Tech", "Systems": "Sys", "Communications": "Comm", "Solutions": "Solns",
    "Distribution": "Dist", "Consulting": "Cnsltg", "Maintenance": "Maint", "Mechanical": "Mech", "Environmental": "Envtl",
    "Transport": "Transp", "Trucking": "Trkg", "Warehousing": "Whsg", "Printing": "Prtg", "Electric": "Elec", "Safety": "Sfty",
    "Fastener": "Fstnr", "Lubricants": "Lubes", "Steel": "Stl", "Metals": "Mtls", "Plastics": "Plstcs", "Aluminum": "Alum",
    "Security": "Sec", "Accounting": "Acctg", "Office": "Ofc", "Building": "Bldg", "Group": "Grp", "Global": "Glbl",
    "Transmission": "Trans", "Container": "Cntr", "Marketing": "Mktg", "Automation": "Automtn", "Janitorial": "Jan",
}
BROAD_LINE_NAMES = ["Industrial Supply", "Supply", "Distribution", "General Supply"]
BROAD_LINE_LEAVES = ["Bearings & Power Transmission", "Fasteners", "Electrical Supplies", "Cutting Tools & Abrasives", "Safety & PPE",
                     "Lubricants & Chemicals", "Stretch Film & Tape", "Labels", "Janitorial Supplies", "Office Supplies", "IT Hardware"]
ANNOTATIONS = [" - East", " - West", " - Plant 2", " (Remit)", " #2", " - HQ", " (ACH)", " - DC", " *USE THIS*", " (NEW)", " c/o AP",
               " - Branch 14", " - Eastfield", " OLD ACCT"]
TERMS = ["Net 30", "Net 45", "Net 60", "Net 15", "Due on receipt", "2/10 Net 30", "Net 90"]
TERMS_P = [0.43, 0.20, 0.10, 0.09, 0.05, 0.09, 0.04]
TERMS_FORMS = {"Net 30": ["Net 30", "NET 30", "N30", "Net 30 Days"], "Net 45": ["Net 45", "NET45", "N45"], "Net 60": ["Net 60", "N60"],
               "Net 15": ["Net 15", "NET 15"], "Due on receipt": ["Due on receipt", "DUE ON RECEIPT", "Immediate"],
               "2/10 Net 30": ["2/10 Net 30", "2% 10 Net 30", "2/10 N30"], "Net 90": ["Net 90", "N90"]}
CONTRACTED = ["Fasteners", "Safety & PPE", "Lubricants & Chemicals", "Corrugated Boxes", "Stretch Film & Tape", "Pallets & Crates",
              "Steel", "IT Hardware", "Janitorial Supplies", "LTL", "Parcel", "Temporary Labor", "Office Supplies", "Telecom"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _pick(rng, cumulative) -> int:
    """An index drawn with the probabilities whose running total is ``cumulative``."""
    return int(np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right"))


def _typo(rng, word: str) -> str:
    """One keying slip in a word: a dropped, doubled, swapped or replaced letter (never the first)."""
    if len(word) < 5:
        return word
    i = int(rng.integers(1, len(word) - 1))
    kind = int(rng.integers(0, 4))
    if kind == 0:
        return word[:i] + word[i + 1:]
    if kind == 1:
        return word[:i] + word[i] + word[i:]
    if kind == 2 and word[i] != word[i + 1]:
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    letters = "aeiou" if word[i].lower() in "aeiou" else "rstlnm"
    new = letters[int(rng.integers(0, len(letters)))]
    return word[:i] + (new if new != word[i].lower() else "x") + word[i + 1:]


def _name_variant(rng, first: str, last: str, descriptor: str, suffix: str) -> str:
    """One way a clerk might key the vendor ``first+last descriptor suffix``."""
    ops = ["case", "suffix", "punct", "abbr", "typo", "annot", "trunc", "space", "dropword", "the"]
    weights = np.array([3.0, 3.0, 2.0, 2.5, 1.5, 1.5, 1.2, 0.5, 0.8, 0.3])
    n = 1 + int(rng.random() < 0.45) + int(rng.random() < 0.15)
    chosen = set(rng.choice(ops, size=n, replace=False, p=weights / weights.sum()))
    root, words = first + last, descriptor.split()
    if "space" in chosen:
        root = f"{first} {last.capitalize()}"
    if "typo" in chosen:
        long_words = [i for i, w in enumerate(words) if len(w) >= 5]
        if rng.random() < 0.6 or not long_words:
            root = _typo(rng, root)
        else:
            i = long_words[int(rng.integers(0, len(long_words)))]
            words[i] = _typo(rng, words[i])
    if "abbr" in chosen:
        short = [i for i, w in enumerate(words) if w in VENDOR_ABBREVIATIONS]
        if short:
            i = short[int(rng.integers(0, len(short)))]
            words[i] = VENDOR_ABBREVIATIONS[words[i]] + ("." if rng.random() < 0.3 else "")
    if "punct" in chosen:
        words = ["and" if w == "&" else w for w in words] if "&" in words else words
    if "dropword" in chosen:
        if len([w for w in words if w != "&"]) >= 2:
            words = words[:-1]
            if words and words[-1] in ("&", "and"):
                words = words[:-1]
        else:
            suffix = ""
    if "suffix" in chosen:
        forms = SUFFIX_FORMS[suffix] if suffix in SUFFIX_FORMS else [""]
        suffix = forms[int(rng.integers(0, len(forms)))]
    comma = "," if ("punct" in chosen and suffix and rng.random() < 0.7) else ""
    name = " ".join([root] + words) + (f"{comma} {suffix}" if suffix else "")
    if "the" in chosen:
        name = "The " + name
    if "annot" in chosen:
        name += ANNOTATIONS[int(rng.integers(0, len(ANNOTATIONS)))]
    if "case" in chosen:
        name = name.upper() if rng.random() < 0.7 else name.lower()
    if "trunc" in chosen:
        name = name.upper()[:int(rng.integers(18, 25))].rstrip(" ,.-&")
    return name


def _noisy_description(rng, text: str, part_number: str = "") -> str:
    """A line description as typed: shortened words, an occasional slip, order boilerplate, a part number."""
    words = text.split()
    if len(words) >= 3 and rng.random() < 0.10:  # catalogue style: "bearing, deep groove ball"
        words = [words[-1] + ","] + words[:-1]
    out = []
    for w in words:
        options = DESCRIPTION_ABBREVIATIONS.get(w.lower().rstrip(","))
        if options and rng.random() < 0.30:
            w = options[int(rng.integers(0, len(options)))] + ("," if w.endswith(",") else "")
        out.append(w)
    if rng.random() < 0.07:
        i = int(rng.integers(0, len(out)))
        out[i] = _typo(rng, out[i])
    text = " ".join(out)
    if part_number and rng.random() < 0.45:
        text += [f" P/N {part_number}", f" #{part_number}", f" ({part_number})"][int(rng.integers(0, 3))]
    r = rng.random()
    if r < 0.10:
        text = BOILERPLATE_BEFORE[int(rng.integers(0, len(BOILERPLATE_BEFORE)))].format(n=int(rng.integers(1000, 99999))) + text
    elif r < 0.22:
        text += BOILERPLATE_AFTER[int(rng.integers(0, len(BOILERPLATE_AFTER)))].format(n=int(rng.integers(1000, 99999)))
    r = rng.random()
    return text.upper() if r < 0.40 else text.lower() if r < 0.60 else text


def generate_sample_data(seed: int = 20, months: int = 24, lines_per_month: int = 700, start: str = "2024-07-01",
                         labelled_months: int = 18) -> SpendData:
    """Simulate ``months`` of purchase-order lines for an invented manufacturer, with the answer key.

    The first ``labelled_months`` carry category labels (about 3% of them wrong, as hand coding is); later
    lines are unlabelled, as new lines are. The same ``seed`` always gives the same data. Not real data.
    """
    rng = np.random.default_rng(seed)
    at = lambda share: int(months * share + 0.5)  # noqa: E731  (a point in the period, as a month number)
    leaves = list(LEAF_SPEC)
    month_starts = pd.date_range(start, periods=months, freq="MS")

    # ------------------------------------------------------------------ vendors
    roots = [(a, b) for a in ROOT_FIRST for b in ROOT_LAST]
    order = rng.permutation(len(roots))
    roots = [roots[i] for i in order]
    vendors: list[dict] = []
    regular: dict[str, list[int]] = {leaf: [] for leaf in leaves}
    tail: dict[str, list[int]] = {leaf: [] for leaf in leaves}
    used_names: set[str] = set()

    def add_vendor(leaf: str, is_tail: bool, root=None, descriptor=None) -> int:
        first, last = root if root is not None else roots.pop()
        options = LEAF_SPEC[leaf][2]
        for _ in range(20):
            desc = descriptor or options[int(rng.integers(0, len(options)))]
            suffix = SUFFIXES[int(rng.choice(len(SUFFIXES), p=SUFFIX_P))]
            name = f"{first}{last} {desc}" + (f" {suffix}" if suffix else "")
            if name not in used_names:
                break
        used_names.add(name)
        vendors.append({"vendor_id": f"V-{len(vendors) + 1:04d}", "name": name, "first": first, "last": last, "descriptor": desc,
                        "suffix": suffix, "leaf": leaf, "tail": is_tail, "terms": TERMS[int(rng.choice(len(TERMS), p=TERMS_P))]})
        (tail if is_tail else regular)[leaf].append(len(vendors) - 1)
        return len(vendors) - 1

    for leaf in leaves:
        for _ in range(int(rng.integers(4, 7))):
            add_vendor(leaf, False)
        for _ in range(int(rng.integers(3, 6))):
            add_vendor(leaf, True)
    # Distinct vendors that share a root (a family of companies, or a coincidence) ...
    for _ in range(12):
        v = vendors[int(rng.integers(0, len(vendors)))]
        other = [leaf for leaf in leaves if PARENT[leaf] != PARENT[v["leaf"]]]
        add_vendor(other[int(rng.integers(0, len(other)))], False, root=(v["first"], v["last"]))
    # ... and near-twins: a different company one letter away, in the same line of business.
    for _ in range(5):
        candidates = [v for v in vendors if not v["tail"] and "twin" not in v]
        v = candidates[int(rng.integers(0, len(candidates)))]
        last = v["last"]
        i = next((i for i, ch in enumerate(last) if ch in "aeiou"), 1)
        twin_last = last[:i] + ("o" if last[i] != "o" else "a") + last[i + 1:]
        j = add_vendor(v["leaf"], False, root=(v["first"], twin_last), descriptor=v["descriptor"])
        v["twin"], vendors[j]["twin"] = True, True
    # One vendor in four also sells in a second subcategory of the same category ...
    second: dict[str, list[int]] = {leaf: [] for leaf in leaves}
    for i, v in enumerate(vendors):
        siblings = [s for s in TAXONOMY[PARENT[v["leaf"]]] if s != v["leaf"]]
        if not v["tail"] and siblings and rng.random() < 0.25:
            second[siblings[int(rng.integers(0, len(siblings)))]].append(i)
    # ... and a few broad-line distributors sell a bit of everything, so the vendor alone does not give the category away.
    for _ in range(6):
        first, last = roots.pop()
        suffix = SUFFIXES[int(rng.choice(len(SUFFIXES), p=SUFFIX_P))]
        desc = BROAD_LINE_NAMES[int(rng.integers(0, len(BROAD_LINE_NAMES)))]
        vendors.append({"vendor_id": f"V-{len(vendors) + 1:04d}", "name": f"{first}{last} {desc}" + (f" {suffix}" if suffix else ""), "first": first,
                        "last": last, "descriptor": desc, "suffix": suffix, "leaf": "", "tail": False,
                        "terms": TERMS[int(rng.choice(len(TERMS), p=TERMS_P))]})
        for leaf in rng.choice(BROAD_LINE_LEAVES, size=int(rng.integers(5, 9)), replace=False):
            second[str(leaf)].append(len(vendors) - 1)
    # Vendors come and go: some regular vendors are only taken on part-way through, and a one-off vendor is used for a few months.
    for leaf in leaves:
        for rank, i in enumerate(regular[leaf]):
            vendors[i]["start"] = int(rng.integers(at(1 / 3), max(at(1 / 3) + 1, at(0.875)))) if (rank >= 2 and rng.random() < 0.15) else 0
        for i in tail[leaf]:
            vendors[i]["start"] = int(rng.integers(-3, months - 2))
            vendors[i]["stop"] = vendors[i]["start"] + int(rng.integers(4, 10))

    # How each vendor's name is keyed: the proper name most of the time, plus variants.
    all_raw: set[str] = set()
    for v in vendors:
        k = int(rng.integers(1, 3)) if v["tail"] else int(np.clip(1 + rng.poisson(2.4), 1, 8))
        raws = [v["name"]] if v["name"] not in all_raw else []
        for _ in range(40):
            if len(raws) >= k:
                break
            candidate = _name_variant(rng, v["first"], v["last"], v["descriptor"], v["suffix"])
            if candidate not in all_raw and candidate not in raws:
                raws.append(candidate)
        all_raw.update(raws)
        weights = np.array([1.0] + [float(w) for w in rng.uniform(0.08, 0.6, len(raws) - 1)])
        records = []
        for j, raw in enumerate(raws):
            terms = v["terms"] if (j == 0 or rng.random() > 0.20) else TERMS[int(rng.choice(len(TERMS), p=TERMS_P))]
            forms = TERMS_FORMS[terms]
            records.append((raw, forms[int(rng.integers(0, len(forms)))]))
        v["records"], v["record_cum"] = records, np.cumsum(weights)

    leaf_vendors, leaf_p = {}, {}
    for leaf in leaves:
        ids = regular[leaf] + second[leaf]
        w = np.array([1.0 / (r + 1) ** 1.2 for r in range(len(regular[leaf]))] + [0.3] * len(second[leaf]))
        leaf_vendors[leaf], leaf_p[leaf] = ids, w / w.sum()
    leaf_cum = {leaf: np.cumsum(p) for leaf, p in leaf_p.items()}

    # ---------------------------------------------------------------- contracts
    contracts, contract_of = [], {}
    bu_shift = dict(zip(BUSINESS_UNITS, rng.normal(0, 0.06, len(BUSINESS_UNITS))))
    bu_shift[BUSINESS_UNITS[int(rng.integers(0, len(BUSINESS_UNITS) - 1))]] = -0.22  # one unit buys off-contract far more often
    expiring = set(rng.choice(len(CONTRACTED), size=2, replace=False).tolist())
    for n, leaf in enumerate(CONTRACTED):
        holders = leaf_vendors[leaf][:2] if rng.random() < 0.25 else leaf_vendors[leaf][:1]
        first_month = int(rng.integers(at(1 / 12), max(at(1 / 12) + 1, at(0.375)))) if rng.random() < 0.45 else -int(rng.integers(1, 12))
        begin = month_starts[0] + pd.DateOffset(months=first_month)
        last = min(months - 1, int(rng.integers(at(0.625), max(at(0.625) + 1, at(0.8333)))))
        end = month_starts[last] + pd.DateOffset(months=1) - pd.Timedelta(days=1) if n in expiring else pd.NaT
        contract_of[leaf] = {"holders": holders, "start": begin, "end": end, "compliance": float(rng.uniform(0.62, 0.92))}
        for h in holders:
            v = vendors[h]
            formal = f"{v['first']}{v['last']} {v['descriptor']}" + (f", {v['suffix']}" if v["suffix"] else "")
            contracts.append({"contract_id": f"C-{len(contracts) + 1:03d}", "category": PARENT[leaf], "subcategory": leaf,
                              "vendor_name": formal, "start_date": begin, "end_date": end})

    # -------------------------------------------------------------------- items
    items: dict[str, list[dict]] = {}
    for leaf, products in PRODUCTS.items():
        rows = []
        for p_index, (product, uom, low, high, specs) in enumerate(products):
            late = p_index == len(products) - 1
            for spec in specs:
                first_month = int(rng.integers(at(0.625), max(at(0.625) + 1, at(0.875)))) if late else 0
                step_month, step = (int(rng.integers(at(0.25), max(at(0.25) + 1, at(0.79)))), float(rng.uniform(0.10, 0.18))) if (
                    PARENT[leaf] == "Raw Materials" and rng.random() < 0.5) else (None, 0.0)
                sellers = list(rng.choice(leaf_vendors[leaf], size=min(len(leaf_vendors[leaf]), int(rng.integers(2, 5))), replace=False,
                                          p=leaf_p[leaf]))
                for h in (contract_of[leaf]["holders"] if leaf in contract_of else []):
                    if h not in sellers:
                        sellers.append(h)
                w = np.array([leaf_p[leaf][leaf_vendors[leaf].index(s)] for s in sellers])
                w[0] *= 2.0
                rows.append({"item_id": "", "text": f"{product} {spec}", "product": product, "spec": spec, "uom": uom,
                             "price": float(np.exp(rng.uniform(np.log(low), np.log(high)))),
                             "first_month": first_month, "step_month": step_month, "step": step, "sellers": sellers, "seller_p": w / w.sum(),
                             "seller_cum": np.cumsum(w),
                             "popularity": float(rng.uniform(0.4, 1.6)),
                             "part_number": f"{''.join(rng.choice(list('ABCDEFGHKLMNPRTW'), 2))}-{int(rng.integers(1000, 9999))}"})
        items[leaf] = rows
    for n, row in enumerate(r for rows in items.values() for r in rows):
        row["item_id"] = f"ITM-{n + 1:04d}"
    factor: dict[tuple, tuple] = {}  # (vendor, item) -> (price factor, injected premium?)

    def price_factor(vendor: int, item: dict, leaf: str) -> tuple:
        key = (vendor, item["item_id"])
        if key not in factor:
            holder = leaf in contract_of and vendor in contract_of[leaf]["holders"]
            chance = 0.0 if holder else 0.45 if vendors[vendor]["tail"] else 0.05 if vendor == item["sellers"][0] else 0.25
            factor[key] = (1.0 + float(rng.uniform(0.08, 0.30)), True) if rng.random() < chance else (float(rng.normal(1.0, 0.012)), False)
        return factor[key]

    # -------------------------------------------------------------------- lines
    leaf_share = np.array([LEAF_SPEC[leaf][0] for leaf in leaves])
    leaf_share = leaf_share / leaf_share.sum()
    bu_cum = {category: np.cumsum(w) for category, w in BU_WEIGHTS.items()}
    rows, truth = [], []
    for t, month in enumerate(month_starts):
        count = int(rng.poisson(lines_per_month * (1 + 0.08 * np.sin(2 * np.pi * t / 12))))
        days = np.sort(rng.integers(0, month.days_in_month, count))
        dates = [month + pd.Timedelta(days=k) for k in range(month.days_in_month)]
        in_force = {leaf: [c["start"] <= day and (pd.isna(c["end"]) or day <= c["end"]) for day in dates] for leaf, c in contract_of.items()}
        on_sale = {}
        for leaf, rows_ in items.items():
            available = [it for it in rows_ if it["first_month"] <= t]
            on_sale[leaf] = (available, np.cumsum([it["popularity"] for it in available]))
        one_offs = {leaf: [i for i in tail[leaf] if vendors[i]["start"] <= t < vendors[i]["stop"]] for leaf in leaves}
        drift = 1.03 ** (t / 12)
        for day, leaf_index in zip(days.tolist(), rng.choice(len(leaves), size=count, p=leaf_share).tolist()):
            leaf = leaves[leaf_index]
            category = PARENT[leaf]
            date = dates[day]
            bu = BUSINESS_UNITS[_pick(rng, bu_cum[category])]
            site = SITES[bu][int(rng.integers(0, len(SITES[bu])))]
            item = None
            if leaf in items:
                available, cumulative = on_sale[leaf]
                item = available[_pick(rng, cumulative)]
            # who it was bought from
            contract = contract_of.get(leaf)
            active = contract is not None and in_force[leaf][day]
            if active and rng.random() < min(0.98, max(0.25, contract["compliance"] + bu_shift[bu])):
                vendor = contract["holders"][0] if (len(contract["holders"]) == 1 or rng.random() < 0.65) else contract["holders"][1]
            elif rng.random() < 0.07 and one_offs[leaf]:
                vendor = one_offs[leaf][int(rng.integers(0, len(one_offs[leaf])))]
            elif active:  # a non-compliant purchase: anyone but the contract holders
                pool, p = (item["sellers"], item["seller_p"]) if item is not None else (leaf_vendors[leaf], leaf_p[leaf])
                keep = [i for i, s in enumerate(pool) if s not in contract["holders"]]
                if not keep:
                    pool, p = leaf_vendors[leaf], leaf_p[leaf]
                    keep = [i for i, s in enumerate(pool) if s not in contract["holders"]]
                started = [i for i in keep if vendors[pool[i]].get("start", 0) <= t]
                keep = started or keep
                vendor = pool[keep[_pick(rng, np.cumsum([p[i] for i in keep]))]]
            else:
                for _ in range(8):  # a vendor not yet taken on cannot be bought from: draw again
                    vendor = item["sellers"][_pick(rng, item["seller_cum"])] if item is not None else leaf_vendors[leaf][_pick(rng, leaf_cum[leaf])]
                    if vendors[vendor].get("start", 0) <= t:
                        break
                else:
                    vendor = leaf_vendors[leaf][0]
            v = vendors[vendor]
            raw_name, terms = v["records"][_pick(rng, v["record_cum"])]
            # what it cost
            typical = LEAF_SPEC[leaf][1]
            premium, uom_error, item_id, uom = 0.0, 0, "", ""
            if item is not None:
                f, injected = price_factor(vendor, item, leaf)
                base = item["price"] * drift * (1 + item["step"] if item["step_month"] is not None and t >= item["step_month"] else 1.0)
                unit_price = round(base * f * (1 + float(rng.normal(0, 0.010))), 2)
                quantity = max(1, int(round(typical * float(rng.lognormal(0, 0.7)) / unit_price)))
                premium = quantity * base * (f - 1) if injected else 0.0
                item_id, uom = (item["item_id"], item["uom"]) if rng.random() > 0.10 else ("", item["uom"])
                if item_id and quantity >= 24 and rng.random() < 0.004:  # keyed by the case instead of by the piece
                    quantity, unit_price, uom_error = quantity // 12, round(unit_price * 12, 2), 1
                text, part = item["text"], item["part_number"]
            else:
                phrases = PHRASES[leaf]
                usable = phrases if t >= at(2 / 3) + (leaf_index % 4) else phrases[:-1]
                text = usable[int(rng.integers(0, len(usable)))].format(
                    n=int(rng.integers(2, 400)), mon=MONTH_NAMES[date.month - 1] + (f" {date.year}" if rng.random() < 0.5 else ""),
                    wk=f"{date.month}/{date.day}", lane=f"{'NSEW'[int(rng.integers(0, 4))]}{int(rng.integers(1, 9))}-DC{int(rng.integers(1, 4))}",
                    yr=date.year)
                quantity, unit_price, part = 1, round(typical * float(rng.lognormal(0, 0.8)), 2), ""
            vague = int(rng.random() < (0.04 if item is not None else 0.05))
            if vague:
                description = VAGUE[int(rng.integers(0, len(VAGUE)))].format(n=int(rng.integers(1000, 99999)))
            else:
                if rng.random() < 0.12:  # only the gist: "tape", "ball bearing 6204-ZZ", "legal services"
                    words = text.split()
                    if item is not None:
                        head = item["product"].split()[-int(rng.integers(1, 3)):]
                        text = " ".join(head) + (f" {item['spec']}" if rng.random() < 0.4 else "")
                    else:
                        text = " ".join(words[:2])
                description = _noisy_description(rng, text, part)
                if rng.random() < 0.12:  # a short text field cuts the rest off
                    description = description[:int(rng.integers(12, 25))].rstrip()
            labelled = t < labelled_months
            label = leaf
            if labelled and rng.random() < 0.03:  # a coding mistake, more often within the same category
                near = [s for s in TAXONOMY[category] if s != leaf]
                label = near[int(rng.integers(0, len(near)))] if (near and rng.random() < 0.6) else leaves[int(rng.integers(0, len(leaves)))]
            line_id = f"L{len(rows) + 1:06d}"
            rows.append({"line_id": line_id, "po_date": date, "vendor_name": raw_name, "description": description, "quantity": quantity,
                         "unit_price": unit_price, "amount": round(quantity * unit_price, 2), "business_unit": bu, "site": site,
                         "item_id": item_id, "uom": uom, "category": PARENT[label] if labelled else "", "subcategory": label if labelled else "",
                         "payment_terms": terms})
            truth.append({"line_id": line_id, "true_vendor_id": v["vendor_id"], "true_vendor": v["name"], "true_category": category,
                          "true_subcategory": leaf, "true_off_contract": int(active and vendor not in contract["holders"]),
                          "true_premium_amount": round(premium, 2), "uom_error": uom_error, "vague_description": vague})
    return validate_data(pd.DataFrame(rows), pd.DataFrame(contracts), pd.DataFrame(truth))
