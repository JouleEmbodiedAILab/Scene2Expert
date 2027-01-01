"""Define the scene groups, observation poses and keypoint channels.

The suite and inferred task family determine the visual group. Survey poses
are in the source world frame and are fixed within each program. The
selected checkpoint defines which object or relationship each channel
represents. All poses describe the end effector in metres."""

import numpy as np
def group(s,i):
    return [0,1,2][s] if s<3 else (3 if i<=3 else 4 if i<=6 else 5 if i<=8 else 6)
CHANNELS=[
 'alphabet_soup bbq_sauce butter chocolate_pudding cream_cheese ketchup milk orange_juice salad_dressing tomato_sauce basket',
 'between center drawer by_cookie by_plate by_ramekin cookie ramekin stove cabinet plate',
 'akita_black_bowl cream_cheese wine_bottle plate wooden_cabinet flat_stove wine_rack top_handle mid_handle switch burner',
 'moka_pot moka_pot_2 akita_black_bowl white_yellow_mug porcelain_mug microwave white_cabinet low_handle flat_stove switch burner',
 'alphabet_soup cream_cheese butter tomato_sauce ketchup orange_juice milk filler0 filler1 filler2 basket',
 'porcelain_mug white_yellow_mug red_coffee_mug chocolate_pudding plate_2 filler0 filler1 filler2 filler3 filler4 plate',
 'black_book white_yellow_mug filler0 filler1 filler2 filler3 filler4 filler5 filler6 filler7 desk_caddy']
CHANNELS=[k.split() for k in CHANNELS]
VIEWS=[
 [[-.105,-.016,.493],[-.11,-.127,.463],[-.09,.115,.46]],
 [[-.096,.024,1.35],[.018,-.090,1.365],[-.156,.133,1.289]],
 [[-.125,0.,1.367],[-.22,.135,1.32],[-.102,-.135,1.365]],
 [[-.095,0.,1.355],[-.11,.14,1.37],[-.10,-.125,1.346]],
 [[-.094,.0,.927],[-.095,-.13,.89],[-.11,.138,.91]],
 [[-.094,.0,.939],[-.095,-.13,.904],[-.11,.138,.904]],
 [[-.244,0.,1.35],[-.235,-.115,1.315],[-.145,.12,1.34]]]
