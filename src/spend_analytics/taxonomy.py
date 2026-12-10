"""The default two-level category tree, and the keyword rules used as a baseline classifier.

The tree is an example for a mid-sized manufacturer. Nothing else in the package depends on these particular
names: the classifier learns whatever categories appear in the labelled lines it is given.
"""

from __future__ import annotations

TAXONOMY: dict[str, list[str]] = {
    "MRO": ["Bearings & Power Transmission", "Fasteners", "Electrical Supplies", "Cutting Tools & Abrasives", "Safety & PPE",
            "Lubricants & Chemicals"],
    "Packaging": ["Corrugated Boxes", "Stretch Film & Tape", "Labels", "Pallets & Crates"],
    "Raw Materials": ["Steel", "Aluminum", "Resins & Plastics"],
    "IT": ["IT Hardware", "Software & Subscriptions", "Telecom", "IT Services"],
    "Facilities": ["Janitorial Supplies", "Building Services", "HVAC & Building Repair", "Utilities", "Security", "Waste & Recycling"],
    "Freight & Logistics": ["Truckload", "LTL", "Parcel", "Ocean & Air", "Warehousing"],
    "Professional Services": ["Legal", "Consulting", "Temporary Labor", "Audit & Tax"],
    "Office & Admin": ["Office Supplies", "Print & Marketing", "Travel & Events"],
}

# A few plain words per subcategory, as a buyer might write them down in an afternoon. A line goes to the
# subcategory with the most keyword hits. This is the baseline the learned classifier has to beat.
KEYWORDS: dict[str, list[str]] = {
    "Bearings & Power Transmission": ["bearing", "v-belt", "belt", "roller chain", "coupling", "sprocket", "pulley"],
    "Fasteners": ["screw", "bolt", "nut", "washer", "threaded rod", "rivet", "anchor"],
    "Electrical Supplies": ["circuit breaker", "contactor", "sensor", "wire", "fuse", "terminal block", "relay", "conduit"],
    "Cutting Tools & Abrasives": ["end mill", "drill bit", "insert", "grinding wheel", "flap disc", "saw blade", "tap", "reamer"],
    "Safety & PPE": ["gloves", "safety glasses", "hard hat", "ear plugs", "vest", "respirator", "face shield"],
    "Lubricants & Chemicals": ["oil", "grease", "cutting fluid", "coolant", "degreaser", "lubricant", "solvent"],
    "Corrugated Boxes": ["corrugated", "box", "carton", "mailer"],
    "Stretch Film & Tape": ["stretch film", "tape", "strapping", "bubble wrap", "shrink film"],
    "Labels": ["label", "thermal ribbon", "tag"],
    "Pallets & Crates": ["pallet", "crate", "skid"],
    "Steel": ["steel", "hot rolled", "cold rolled", "a36", "1018"],
    "Aluminum": ["aluminum", "aluminium", "6061", "5052", "extrusion"],
    "Resins & Plastics": ["resin", "polypropylene", "hdpe", "abs", "nylon", "masterbatch", "pellets"],
    "IT Hardware": ["laptop", "monitor", "docking station", "keyboard", "switch", "access point", "scanner", "memory"],
    "Software & Subscriptions": ["license", "subscription", "software", "saas", "renewal", "cloud hosting"],
    "Telecom": ["mobile", "internet", "sip trunk", "phone", "circuit", "wireless plan"],
    "IT Services": ["helpdesk", "managed services", "cabling", "cybersecurity", "it support", "implementation"],
    "Janitorial Supplies": ["paper towels", "trash liners", "floor cleaner", "hand soap", "toilet tissue", "wipes", "mop"],
    "Building Services": ["janitorial service", "landscaping", "snow removal", "pest control", "window cleaning", "lawn"],
    "HVAC & Building Repair": ["hvac", "plumbing", "roof", "dock door", "sprinkler", "repair", "boiler", "chiller"],
    "Utilities": ["electricity", "natural gas", "water", "sewer", "kwh", "utility"],
    "Security": ["guard", "alarm", "access control", "cctv", "badge", "camera"],
    "Waste & Recycling": ["dumpster", "scrap", "hazardous waste", "recycling", "disposal", "waste"],
    "Truckload": ["truckload", "ftl", "dry van", "flatbed", "full load"],
    "LTL": ["ltl", "less than truckload", "liftgate", "class 70", "class 85"],
    "Parcel": ["parcel", "small package", "courier", "overnight", "ground shipping"],
    "Ocean & Air": ["ocean", "air freight", "container", "customs", "drayage", "brokerage"],
    "Warehousing": ["storage", "3pl", "cross dock", "warehousing", "handling"],
    "Legal": ["legal", "counsel", "patent", "attorney", "litigation"],
    "Consulting": ["consulting", "advisory", "study", "assessment", "project phase"],
    "Temporary Labor": ["temp labor", "contract labor", "staffing", "week ending", "temporary"],
    "Audit & Tax": ["audit", "tax", "bookkeeping", "accounting"],
    "Office Supplies": ["copy paper", "toner", "pens", "folders", "sticky notes", "binder", "stapler"],
    "Print & Marketing": ["printing", "brochure", "trade show", "banner", "advertising", "website"],
    "Travel & Events": ["airfare", "hotel", "car rental", "catering", "lodging", "flight"],
}

PARENT: dict[str, str] = {sub: cat for cat, subs in TAXONOMY.items() for sub in subs}
LEAVES: list[str] = [sub for subs in TAXONOMY.values() for sub in subs]
