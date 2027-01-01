"""Map the suite and instruction to a known task family.

The parser strips simulator suffixes, then evaluates ordered phrase and
object tests. Its vocabulary includes aliases from public LIBERO-Plus
paraphrases. The result is a suite-local route or None. The controller
maps that route to the training catalog before selecting a visual expert.
An unmatched instruction counts as a failed episode."""

import re
def instruction(raw):
    t=re.sub('[_-]',' ',raw.lower()).strip()
    return re.split(r'\s(?:view|add|level|table|tb|light|noise|initstate)\s*\d',t,maxsplit=1)[0].strip()
def choose(s,raw):
    t=instruction(raw)
    h=lambda expr: bool(re.search(r'\b(?:'+expr+r')\b',t))
    if not t:return None
    drawer=h('drawer[s]?|pullout|sliding compartment|compartment|draw')
    cabinet=h('cupboard[s]?|cabinet[s]?|cabinetry|wooden|dresser|chest|storage|furniture|shelf|bureau')
    stove=h('stove(?:top)?|hob|cooktop|cook(?:ing|er)|burner[s]?|range|hot ?plate|heating')
    plate=h('plate[s]?|platter|dish|saucer|flat dishware|tray')
    dessert=h('pudding|chocolate|cocoa|dessert|custard|sweet')
    butter=h('butter|buttery|churned|churning|fat|toast|solid dairy|yellow block|dairy solid')
    if s=='libero_10':
        if dessert:return 8
        if h('book|novel|caddy|organizer|back compartment|reading|volume|pages|textbook|tome|literary'):return 9
        if drawer or cabinet or h('bowl|bottom|lowest'):return 1
        if butter:return 6
        if h('tomato(?:es)?|sauce|red|marinara|condiment'):return 5
        if h('soup|broth|alphabet|cheese|cream|letter[s]?|basket|spread|spreadable|box'):return 4
        if plate or h('left|leftmost|leftward|rightmost|lefthand|leftside'):return 7
        if h('microwave[s]?|oven|door|shut|close|seal|mug[s]?|cup[s]?|yellow'):return 2
        if h('both|two|pair|each|pots|brewers|percolators|makers'):return 3
        if stove or h('turn|power|activate|coffee|moka|pot|ignite|appliance'):return 0
    if s=='libero_spatial':
        if drawer or h('uppermost|highest compartment'):return 2
        if h('between|midway|flanked|sandwiched|among'):return 0
        if h('center|centre|central|middle|midpoint'):return 1
        if stove:return 8
        if cabinet:return 9
        near=h('next|beside|alongside|adjacent|near|close|side|by|neighboring|neighbouring|neighbour|neighbor|proximity')
        if h('cookie[s]?|biscuit[s]?|snack|packaging|box|container of|carton|treat[s]?|sweet[s]?|package'):return 3 if near else 6
        if h('rame?kin[s]?|ramequin|small|custard|baking|ceramic|souffle|tiny|little|miniature|individual|condiment|sauce|dipping|cup|r[a-z]+kin'):return 5 if near else 7
        if near or plate:return 4
    if s=='libero_object':
        if h('catsup|ketchup'):return 4
        if dessert:return 8
        if h('juice|orange[s]?|citrus|oj'):return 9
        if h('soup|alphabet|letter[s]?|broth|noodle[s]?'):return 0
        if h('cheese|cream|philadelphia|cheesy|bagel[s]?|soft spread'):return 1
        if butter:return 6
        if h('barbecue|bbq|barbeque|grill(?:ed|ing)?|smok[yey]+|cookout'):return 3
        if h('dressing|salad|greens|leafy|vinaigrette'):return 2
        if h('burger[s]?|fries|red condiment|hot dog[s]?|tomato based condiment'):return 4
        if h('tomato(?:es)?|pasta|spaghetti|marinara|red sauce|crushed'):return 5
        if h('milk|cow[s]?|white|dairy|cereal|beverage|drink'):return 7
        if h('spread|yellow|bread|cooking'):return 6
    if s=='libero_goal':
        if h('wine|bottle[s]?|vino|alcohol|vintage|grape[s]?|merlot|champagne|rack|holder'):
            return 8 if h('rack|holder|stand|cradle|slot|wine storage') or not cabinet else 7
        if h('cheese|cream|dairy|spread|package|pack|butter|carton|philadelphia'):return 6
        bowl=h('bowl[s]?|basin|dishware|vessel|container|dish')
        if drawer or h('middle|central|second|uppermost'):
            return 9 if bowl or h('top|upper|uppermost|first|highest') else 2
        if h('front|forward|push|slide|forefront') and (plate or stove):return 0
        if h('turn|switch|activate|power|ignite|start') and not bowl:return 1
        if cabinet:return 5
        if stove:return 4 if bowl else 1
        if plate or bowl:return 3
    return None
