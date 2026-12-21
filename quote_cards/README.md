# Bulwark pull-quote cards (paid social)

Animated pull-quote share cards, separate from the article motion cards in `../articles`. This note is the handoff:
what was decided, how to make a card, and what is open.

## The approved design: C1 (collage)

`collage.py` → `C1(cfg, fmt)`. C1 is the standard card, for newsletter and non-newsletter quotes alike.

- **Background**: the newsletter's brand texture (`textures/newsletters/`), or the Bulwark brand red
  (`../BACKGROUNDS/BULWARK-BACKGROUND-RED.jpg`) for quotes not from a newsletter.
- **Author**: a cut-out "sticker" (person cut-out, `cutouts/<slug>.png`, made with `../cutout.py` from
  `../headshots/<slug>.jpg`). It has a solid off-white border cut in straight, angular facets and a soft drop shadow,
  like the podcast art. It sits bottom-right, running off the edge.
- **Quote**: Special Gothic **Condensed** (width 75), bold, with more line spacing than default (`lhk=1.22`). A large
  opening quote mark sits top-left, and the closing ” hangs on the last word. Keep the source's punctuation, and end the
  sentence with a period.
- **Emphasis** (`highlight`): Bulwark-red type on torn white paper patches (black type on the red backgrounds: brand red, Morning Shots, Hollywood) (`"highlight_color": "ink"` or a hex overrides it per card), with space opened up so a patch never
  covers neighbouring words. This is used on every background.
- **Attribution**: `— NAME` on a torn paper strip, in Special Gothic **Semi Expanded** (width 112.5, per the designer:
  complementary type, to avoid the wall-of-text look). It sits right after the quote: the gap from the quote's last
  line to the attribution matches the gap from the quote mark to the first line, measured on the ink.
- **Newsletter title tag**: a small plain-text tag beside the quote mark (no newsletter lockups or logos). It's black
  with white type, or Bulwark red on dark backgrounds.
- **Logo**: the full horizontal Bulwark wordmark (ship + THE BULWARK, never the ship icon alone). It sits bottom-left:
  white, or black on light backgrounds.
- **Readability is key**: `palette()` picks white or ink quote type per background (WCAG contrast, judged on the
  pattern). White type on mid-tone backgrounds (Huddled Masses, Breakdown, Overtime) gets a soft dark shadow. The brand-red background
  is toned down a touch (a little darker and less saturated), and its shadow is lighter.

### Newsletters → backgrounds

| key | tag | background |
|---|---|---|
| triad | JVL'S TRIAD | bg-01 black tridents |
| morning-shots | MORNING SHOTS | bg-02 red cannons |
| press-pass | PRESS PASS | bg-03 brown Capitol |
| false-flag | FALSE FLAG | bg-04 yellow flags (ink type, black logo) |
| the-opposition | THE OPPOSITION | bg-05 navy arrows |
| receipts | RECEIPTS | bg-06 green dollar signs |
| hollywood | THE BULWARK GOES TO HOLLYWOOD | bg-07 red statues |
| huddled-masses | HUDDLED MASSES | bg-08 olive torches |
| the-breakdown | THE BREAKDOWN | bg-09 orange speech bubbles |
| overtime | OVERTIME | bg-10 slate clocks |
| focus-group | THE FOCUS GROUP | bg-11 light blue (ink type, black logo) |

`bg-01`–`bg-10` are the artboards of `THE_BULWARK_NEWSLETTERS_BACKGROUNDS.ai`, rendered at 216 dpi. `bg-11` was
supplied separately.

**Auto-fill**: if a card has a `source` link and no `newsletter`, `newsletter.py` looks the article up (Substack post
API → section id → section slug → our key). It writes the result into card.json, where it can be overridden;
`"newsletter": null` forces the red. Sections outside the 11 newsletters get the red.

## Animation (`collage_anim.py`): 10s loop

- Frame 0 already shows the sticker, quote mark, title tag, logo and first quote line with its emphasis. **Always start
  with something on screen.**
- Everything else is "slapped on" like paper: it drops in slightly large and tilted, then lands with a small
  overshoot. The quote comes in line by line about 0.21s apart, and each emphasis patch lands in sequence with its own
  line (not after the whole quote). Then the name strip. The logo doesn't animate: it sits still at the bottom from frame 0, so the eye stays on the quote. The build is done by about 2s.
- The sticker sways gently, two cycles per loop.
- Nothing fades out at the end: the finished card holds to the last frame (per the user), and the loop restarts at frame 0.

## Making a card

```
cards/<slug>/card.json:
{ "quote": "...", "highlight": "exact phrase from the quote", "author": "CATHERINE RAMPELL",
  "headshot": "catherine-rampell", "source": "<article url>", "out": "<slug>",
  "formats": ["4x5", "1x1", "9x16", "16x9"] }
```

Credit Jonathan V. Last as **JVL** (`"author": "JVL"`), the name readers know him by. Other authors use their full name.

```
python3 ../cutout.py ../headshots/<slug>.jpg cutouts/<slug>.png    # once per author
python3 collage.py cards/<slug>/card.json [--formats 4x5]           # stills (C1 and C2)
python3 collage_anim.py cards/<slug>/card.json --layouts C1        # animations
```

**No photo**: leave out `headshot` for speakers with no photo (focus-group participants: `"author": "GERALD, 36, FROM ARIZONA"`). C1 drops the sticker and the quote takes its room (`C1_NOPHOTO`); C2 is skipped. Don't stand in the host's photo, which would read as if she said it.

A short highlight (up to 4 words) is kept on one line, so it gets a single paper patch. `"highlight_wrap": true` lets
it break across lines like the rest of the text (e.g. to avoid an awkward early line break).

`highlight` can also be a list of phrases for more than one patch (each run gets its own patch, even on the same line).
A phrase may end inside a glued token: "shamelessness—to" is split after the dash, and "candidate. . . I" is split so
the patch stops at "candidate" and the ellipsis stays whole after it.

In 9:16 the face is kept above the caption overlay: the chin is found from the cut-out's silhouette (the neck is its
narrowest row) and kept above y 1480. If a long quote pushes the name too low, the photo gets a little smaller (to
70%) and sits right under the name. Only past that does the quote get smaller.

The 9:16 layouts keep text, logo and face clear of the platform overlays: the top 250px, the bottom 420px and the
right 140px.

## Promo cards (P1, P2, P3): no author

For Bulwark+ offers such as the 30-day free trial (`cards/bulwark-plus-trial`). The user rejected two earlier tries as
cluttered and off-brand: a collage with a "30 DAYS FREE" stamp, a CTA strip and drop shadows, and then a plain red
version. They picked three of five still directions (`explore_promo.py`, X1/X3/X5), now in `collage.py`:

- **P1, black appeal** (X1): brand black, a red JOIN THE BULWARK tag with the white wordmark at the end of its row,
  and a neon-yellow marker on the offer (the article cards' appeal look).
- **P2, split** (X3): a brand-red panel with the big stacked wordmark, a red rule, and the offer on black below.
  The user dropped it; the code is kept for reference but not rendered (4:5 only).
- **P3, light** (X5): an off-white page, ink type with the offer in red, the black-and-red wordmark and a red bar
  along the top.

P1 and P3 follow the short line with **Subscribe on [Substack]** on the same line, as if it were the next sentence:
"Come ride with us. Subscribe on [logo]". It's in the same type and colour, using Substack's own wordmark with the
flag (`logos/substack-wordmark.png`, from substack.com/brand), recoloured to one colour. The wordmark matches the
type's ascender height and sits on its baseline. The line eases its size down (to 75%) to stay on one line. It reminds
readers that Bulwark+ is a Substack subscription, since people write in confused about the platform. Set
`"substack": false` to drop it. (A first version had it as a separate lockup in the lower right.)

All three follow the appeal conventions (`../README.md`). The offer is the headline (no closing period) and starts
its own line, highlighted. There's an optional short line (`sub`), and no CTA button, stamp or other extra. The 4:5
keeps its bottom 170px empty. Animation: frame 0 shows the tag, the logo and the first headline line. The offer lands
with its highlight, then the short line, at a slower pace than the quote cards (build done by about 1.2s). Then
the headline and short line float gently, about 5px up and down, twice per loop. The tag and logo stay still, and
nothing fades out. P1 and P3 come in all four sizes (`P1_FMT`,
`P3_FMT`). The 9:16 keeps everything inside y 250–1500 and clear of the right 140px.

```
{ "headline": "Try Bulwark+ free for 30 days", "highlight": "free for 30 days", "sub": "Come ride with us.",
  "tag": "JOIN THE BULWARK", "out": "bulwark-plus-trial" }
```

**Email GIFs** (`cards/bulwark-plus-trial/email/`) are made from the 16:9 videos: 600px wide (the email column), 12fps,
40 colours (palette from the whole clip, so the brand red and the neon yellow stay true), no dithering, and only the
changed area of each frame stored. That's about 550KB each. They play in the same order as the video, opening
animation first; the user wanted the build at the start. Desktop Outlook shows only the first frame, which has the
tag, "Try Bulwark+", the logo and the Substack line, but not the offer.

```
ffmpeg -i X_16x9.mp4 -vf "fps=12,scale=600:-1:flags=lanczos,split[a][c];[a]palettegen=max_colors=40:stats_mode=full[p];
  [c][p]paletteuse=dither=none:diff_mode=rectangle" -loop 0 X_16x9_email.gif
```

A card with `headline` renders P1 and P3 in all four sizes with both `collage.py` and `collage_anim.py`.

## Other files and earlier directions (kept for reference, not in use)

- `quote_card.py` holds the A2/A3/B2 layouts and the `Scene` layer recorder; `anim.py` animates them. A2 (headshot on
  the poster-wall texture over a red quote panel) and B2 were approved earlier, then superseded by C1. The user
  disliked A3 (quote on top, framed headshot).
- `collage.py` C2 is the "torn strip" version on black, with yellow #FFBA2E emphasis strips; the user liked it, but
  C1 was chosen. C3 is an unused exploration.
- `explore.py` holds the first six static directions.
- Test quote: `cards/budget-nerds` (Catherine Rampell, Receipts).

## Open / next

- Only Catherine Rampell has a cut-out so far; other authors need `cutout.py` run on their headshot. Headshots must
  be a grey subject on a flat colour, or check the cut-out by eye.
- The brand book wasn't seen; "Semi Expanded" was assumed to be width 112.5 on the variable font.
