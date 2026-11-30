# Gabarito: gêneros da ordem Chiroptera (morcegos), lista obtida no GBIF (gbif.org).
# Usado em dois momentos:
#   1) na prospecção, para conferir pelo nome os candidatos que o modelo sugere
#      (simula a consulta manual ao GBIF, feita só para os candidatos);
#   2) no final, para medir o desempenho da classificação dos 8426 organismos.

BAT_GENERA = {
    "Acerodon", "Aethalops", "Alionycteris", "Ametrida", "Amorphochilus",
    "Anoura", "Anthops", "Antrozous", "Aproteles", "Ardops", "Ariteus",
    "Artibeus", "Asellia", "Aselliscus", "Balantiopteryx", "Balionycteris",
    "Barbastella", "Boneia", "Brachyphylla", "Cardioderma", "Carollia",
    "Casinycteris", "Centronycteris", "Centurio", "Chaerephon", "Chalinolobus",
    "Cheiromeles", "Chiroderma", "Chironax", "Choeroniscus", "Choeronycteris",
    "Chrotopterus", "Cloeotis", "Coelops", "Coleura", "Cormura",
    "Corynorhinus", "Craseonycteris", "Cynopterus", "Cyttarops", "Desmodus",
    "Diaemus", "Diclidurus", "Diphylla", "Dobsonia", "Dyacopterus",
    "Ectophylla", "Eidolon", "Emballonura", "Eonycteris", "Epomophorus",
    "Epomops", "Eptesicus", "Erophylla", "Euderma", "Eudiscopus", "Eumops",
    "Furipterus", "Glischropus", "Glossophaga", "Haplonycteris",
    "Harpiocephalus", "Harpyionycteris", "Hesperoptenus", "Hipposideros",
    "Histiotus", "Hylonycteris", "Hypsignathus", "Hypsugo", "Ia",
    "Idionycteris", "Kerivoula", "Laephotis", "Lasionycteris", "Lasiurus",
    "Latidens", "Lavia", "Leptonycteris", "Lichonycteris", "Lionycteris",
    "Lonchophylla", "Lonchorhina", "Lophostoma", "Macroderma", "Macroglossus",
    "Macrophyllum", "Macrotus", "Megaderma", "Megaerops", "Megaloglossus",
    "Melonycteris", "Mesophylla", "Micronycteris", "Micropteropus",
    "Mimetillus", "Mimon", "Miniopterus", "Molossops", "Molossus",
    "Monophyllus", "Mops", "Mormoops", "Mormopterus", "Mosia", "Murina",
    "Musonycteris", "Myonycteris", "Myopterus", "Myotis", "Mystacina",
    "Myzopoda", "Nanonycteris", "Natalus", "Neopteryx", "Noctilio",
    "Notopteris", "Nyctalus", "Nycteris", "Nycticeius", "Nyctimene",
    "Nyctinomops", "Nyctophilus", "Otomops", "Otonycteris", "Otopteropus",
    "Paracoelops", "Paranyctimene", "Penthetor", "Peropteryx", "Pharotis",
    "Philetor", "Phylloderma", "Phyllonycteris", "Phyllops", "Phyllostomus",
    "Pipistrellus", "Platalina", "Platyrrhinus", "Plecotus", "Plerotes",
    "Promops", "Ptenochirus", "Pteralopex", "Pteronotus", "Pteropus",
    "Pygoderma", "Rhinolophus", "Rhinonicteris", "Rhinophylla", "Rhinopoma",
    "Rhogeessa", "Rhynchonycteris", "Rousettus", "Saccolaimus", "Saccopteryx",
    "Scleronycteris", "Scotoecus", "Scotomanes", "Scotonycteris",
    "Scotophilus", "Sphaerias", "Sphaeronycteris", "Stenoderma", "Sturnira",
    "Styloctenium", "Syconycteris", "Tadarida", "Taphozous", "Thoopterus",
    "Thyroptera", "Tomopeas", "Tonatia", "Trachops", "Triaenops",
    "Tylonycteris", "Uroderma", "Vampyressa", "Vampyrodes", "Vampyrum",
    "Vespertilio",
}


def genus(name):
    # o nome científico vem como "Genero_especie", o gênero é a primeira parte
    return name.split("_")[0]


def isBat(name):
    return genus(name) in BAT_GENERA
