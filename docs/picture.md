# The picture

One picture with three full-body views of the same character: front, side, back.

| Needed | Why |
|---|---|
| T-pose, or an A-pose with the arms clear of the body | arms that touch the body become one piece with it and cannot be rigged. The T-pose is the safer choice: raised arms stretch the cloth at the shoulder |
| Pure white background, no shadow on the floor | the figure is cut out by colour |
| Same height, gaps between the figures | the views are measured against each other |
| Order front, side, back; the side view is a strict profile | the views are matched by order. Whether the side view looks right or left is found by the toes |
| Even light | light in the picture ends up in the texture |

## Prompt

Works with image generators that follow long prompts. Replace the last line with your character.

```text
Character turnaround sheet, 16:9, three full-body views of the same character in one row: front view, side view, back view. The side view is a strict 90-degree profile facing the right edge of the image. Strict T-pose in all three views: both arms stretched straight out sideways at shoulder height, palms down, legs slightly apart. In the side view the near arm points straight at the camera. All three figures have exactly the same height, feet on the same line, wide empty gaps between them, nothing touching or cropped. Pure white background, no floor, no shadow, no text. Soft even studio light, orthographic view, clean stylized 3D toy render.
Character: cute chibi boy with a big head, short curly black hair, dark brown skin, bright blue long-sleeved hoodie with the hood down and an orange stripe across the chest, green long trousers, purple sneakers.
```

If the generator accepts a reference picture, attach a T-pose sheet that worked and start with: `Use the attached image only as a reference for layout, pose and rendering style. Create a new character.`

### Low-poly sheet

For a picture that already has the look of a low-poly game, replace the last sentence before `Character:` (from `Soft even studio light`) with:

```text
Stylized low-poly game character, large flat facets with one solid colour each, hard edges, no outlines, no texture detail, no gradients, soft even light, orthographic view.
```

Set **picture** on *T-Pose Sheet* and **style** on *Build Character* to `low poly`.

## What makes it easier

- Clearly different colours for skin, hair and each piece of clothing. Beige trousers next to light skin are hard to tell apart.
- Long hair behind the shoulders, not on the arms.
- Flat hands with the palms down.
- No capes, bags, weapons or wide sleeves in the first try.
