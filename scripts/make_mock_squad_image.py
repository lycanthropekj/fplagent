"""Draw a mock FPL 'Pick Team' screenshot so the vision path can be run end to end.

A synthetic image proves the JSON contract and the error handling. It does not
prove the model can read a real FPL screenshot — real ones have shirt badges,
fixture chips, price overlays and mobile crops, and none of that is here.
"""
from PIL import Image, ImageDraw, ImageFont

W, H = 900, 1150
PITCH, LINE, INK, SUB = (18, 92, 52), (255, 255, 255), (255, 255, 255), (200, 220, 205)


def font(size, bold=False):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


ROWS = [
    [("Raya", "ARS")],
    [("Gabriel", "ARS"), ("Virgil", "LIV"), ("Saliba", "ARS")],
    [("B.Fernandes", "MUN"), ("Saka", "ARS"), ("Palmer", "CHE"), ("Semenyo", "MCI")],
    [("Haaland", "MCI"), ("Isak", "LIV"), ("Watkins", "AVL")],
]
BENCH = [("Pickford", "EVE"), ("J.Timber", "ARS"), ("O'Reilly", "MCI"), ("Mbeumo", "MUN")]
CAPTAIN, VICE = "Haaland", "Saka"

img = Image.new("RGB", (W, H), PITCH)
d = ImageDraw.Draw(img)

d.rectangle([0, 0, W, 70], fill=(37, 0, 66))
d.text((24, 22), "Gameweek 1  ·  Pick Team", font=font(26, True), fill=INK)
d.text((W - 300, 24), "Bank £0.5m   Value £100.0m", font=font(19), fill=(180, 255, 210))

for i in range(1, 4):                      # pitch markings
    d.line([(0, 70 + i * 210), (W, 70 + i * 210)], fill=(40, 120, 75), width=2)


def card(cx, cy, name, team, tag=None):
    d.rounded_rectangle([cx - 78, cy - 52, cx + 78, cy + 40], 10, fill=(255, 255, 255))
    d.rounded_rectangle([cx - 78, cy - 52, cx + 78, cy + 4], 10, fill=(60, 70, 90))
    d.text((cx, cy - 24), team, font=font(20, True), fill=INK, anchor="mm")
    d.text((cx, cy + 22), name, font=font(17, True), fill=(20, 20, 30), anchor="mm")
    if tag:
        d.ellipse([cx + 52, cy - 68, cx + 84, cy - 36], fill=(255, 200, 0))
        d.text((cx + 68, cy - 52), tag, font=font(17, True), fill=(0, 0, 0), anchor="mm")


for r, row in enumerate(ROWS):
    y = 160 + r * 210
    for i, (name, team) in enumerate(row):
        x = W * (i + 1) // (len(row) + 1)
        tag = "C" if name == CAPTAIN else ("V" if name == VICE else None)
        card(x, y, name, team, tag)

d.rectangle([0, H - 190, W, H], fill=(12, 60, 36))
d.text((24, H - 178), "Substitutes", font=font(20, True), fill=SUB)
for i, (name, team) in enumerate(BENCH):
    card(W * (i + 1) // 5, H - 80, name, team)

img.save("mock_squad.png")
print(f"wrote mock_squad.png  {img.size[0]}x{img.size[1]}")
