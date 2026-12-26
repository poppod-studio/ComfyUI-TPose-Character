# The picture

[ภาษาไทย](picture.th.md)

One picture with three full-body views of the same character. The character can only be as good as this picture, so compare it with the example before you start a run.

![a picture that works](images/sheet_guide.jpg)

| | Needed | Why |
|---|---|---|
| **1 2 3** | Front, side, back, in this order. The side view is a strict profile and may look right or left | the views are matched by order |
| **4** | T-pose: arms straight out at shoulder height, in the side view too. An A-pose with the arms clear of the body also works | arms that touch the body become one piece with it. Arms that have to be raised stretch the cloth at the shoulder |
| **5** | Same height, feet on one line | the views are measured against each other |
| **6** | Wide gaps between the figures | figures that touch cannot be told apart |
| **7** | A gap between the legs | the legs would become one piece |
| | Pure white background without a shadow on the floor, even light | the figure is cut out by colour, and light in the picture ends up in the texture |

The example is [example_workflows/tpose_sheet.jpg](../example_workflows/tpose_sheet.jpg).

## Pictures that go wrong

Image generators often make these mistakes. The middle column is what the *T-Pose Sheet* node really does with them. **C is the one to look for yourself.**

![common mistakes](images/sheet_mistakes.jpg)

| | Mistake | What the node does | Sentence to add to the prompt |
|---|---|---|---|
| **A** | figures touch | stops | `Leave a wide empty white gap between the three figures. The hands must not reach the next figure.` |
| **B** | side view turned towards the camera | goes on with a warning | `The middle figure is a strict 90-degree side profile: only one eye visible, the chest points at the right edge of the image.` |
| **C** | T-pose in front and back, but the arm hangs down in the side view | **goes on without a warning**, although the views contradict each other | `In the side view the arm is raised too: the near arm points straight at the camera, so only the hand and the end of the sleeve are visible. No arm hangs down.` |
| **D** | one figure is smaller | goes on with a warning | `All three figures have exactly the same height: tops of the heads on one line, feet on one line.` |
| **E** | grey background or shadows on the floor | goes on with a warning; a grey rim stays around the figure | `Pure white #FFFFFF background, no floor, no gradient, no shadow.` |
| **F** | arms hang down | raises them when there is a clear gap to the body; the shoulders are stretched. Without a gap it stops | `Strict T-pose: both arms horizontal at shoulder height, straight elbows.` |

The sentences are suggestions: generators do not always follow them. Making a new picture is often quicker than repairing one.

## Prompt: soft shading

Copy all of it and change only the line that starts with `Character:`. For an adult, end the first paragraph with `clean stylized 3D game character render` instead of `toy render`.

```text
Character turnaround sheet, 16:9, three full-body views of the same character in one row: front view, side view, back view. The side view is a strict 90-degree profile facing the right edge of the image. Strict T-pose in all three views: both arms stretched straight out sideways at shoulder height, palms down, legs slightly apart. In the side view the near arm points straight at the camera. All three figures have exactly the same height, feet on the same line, wide empty gaps between them, nothing touching or cropped. Pure white background, no floor, no shadow, no text. Soft even studio light, orthographic view, clean stylized 3D toy render.
Character: cute chibi boy with a big head, short curly black hair, dark brown skin, bright blue long-sleeved hoodie with the hood down and an orange stripe across the chest, green long trousers, purple sneakers.
```

If the generator accepts a reference picture, attach the [example sheet](../example_workflows/tpose_sheet.jpg) and start the prompt with: `Use the attached image only as a reference for layout, pose and rendering style. Create a new character.`

### Examples

These are the real prompts, the pictures they gave, and the finished characters. **picture** and **style** are both `smooth`.

**Short hair, short sleeves, shorts**

![Short hair, short sleeves, shorts](images/example_blonde.jpg)

```text
Character: cute chibi girl with a big head, short golden blonde bob hair, light skin, teal short-sleeved t-shirt with a yellow star on the chest, dark blue knee-length shorts, bare forearms and lower legs, red sneakers.
```

**Hoodie and long trousers**

![Hoodie and long trousers](images/example_hoodie.jpg)

```text
Character: cute chibi boy with a big head, short curly black hair, dark brown skin, bright blue long-sleeved hoodie with the hood down and an orange stripe across the chest, green long trousers, purple sneakers.
```

**Long hair and a skirt**

![Long hair and a skirt](images/example_skirt.jpg)

```text
Character: cute chibi girl with a big head, long straight reddish-brown hair falling behind the shoulders to the middle of the back, light tan skin, green long-sleeved blouse, knee-length purple pleated skirt with a gold hem, dark grey knee socks, brown shoes.
```

**Adult proportions**

![Adult proportions](images/example_adult.jpg)

```text
Character: stylized adult male adventurer, about six heads tall with a normal-sized head, short brown hair and a short brown beard, medium skin, dark green jacket with sleeves rolled to the elbows, brown leather belt, blue trousers, tall brown boots, no weapon, no backpack.
```

**Robot**

![Robot](images/example_robot.jpg)

```text
Character: cute chibi robot with a big rounded head, orange and dark blue matte metal body, two round glowing cyan eyes, short antenna on top of the head, round shoulder and elbow joints, simple mitten hands, chunky blue feet.
```

## Prompt: low poly

For a picture that already looks like a low-poly game. Set **picture** on *T-Pose Sheet* and **style** on *Build Character* to `low poly`.

```text
Character turnaround sheet, 16:9, three full-body views of the same character in one row: front view, side view, back view. The side view is a strict 90-degree profile facing the right edge of the image. Strict T-pose in all three views: both arms stretched straight out sideways at shoulder height, palms down, legs slightly apart. In the side view the near arm points straight at the camera. All three figures have exactly the same height, feet on the same line, wide empty gaps between them, nothing touching or cropped. Pure white background, no floor, no shadow, no text.
Style: stylized low-poly 3D game character, flat shaded, large clean polygon facets with hard edges, simple chunky shapes, one solid flat color per material, no texture, no gradients, no fabric pattern, no fine wrinkles, no wireframe lines. Hair is a few big solid angular chunks. Hands are simple mitten-like blocks with a separate thumb. Simple face: small flat eyes, thick eyebrows, simple nose, small flat mouth. Soft even light, very low contrast between facets, no glossy highlights, orthographic view.
Character: adult woman with normal proportions, dark brown hair shaved at the sides and tied in a short high ponytail, one long blonde strand on each side of the face, tan skin, short white and grey jacket with teal trim, grey crop top, dark navy trousers with teal side stripes, grey belt and knee pads, black wrist guards, dark grey boots.
```

With a reference picture, start with: `Use the attached image only as a reference for layout and pose, not for style. Create a new character.`

### Examples

Here the lines **describe** the pictures. They are not the exact prompts that made them, so your result will differ more.

**Ponytail, open jacket, coloured trims**

![Ponytail, open jacket, coloured trims](images/example_punk.jpg)

```text
Character: adult woman with normal proportions, dark brown hair shaved at the sides and tied in a short high ponytail, one long blonde strand on each side of the face, tan skin, short white and grey jacket with teal trim, grey crop top, dark navy trousers with teal side stripes, grey belt and knee pads, black wrist guards, dark grey boots.
```

**Goggles, mask and a small backpack**

![Goggles, mask and a small backpack](images/example_pilot.jpg)

```text
Character: adult man with normal proportions, short dark grey spiky hair, tan skin, orange goggles with a red strap, grey gas mask, red hooded jacket with a white and orange chest plate, small red backpack, grey trousers with red side panels, dark red gloves, tall light grey boots.
```

**A-pose, hair over one shoulder**

![A-pose, hair over one shoulder](images/example_ranger.jpg)

```text
Character: adult woman with normal proportions, long dark brown hair swept over one shoulder, light skin, cream sleeveless vest with a high collar over a dark brown top, red waist sash, brown trousers, grey belt with small pouches, long dark grey gloves, tall dark grey boots.
```

## Writing your own character line

- Name body type, hair, skin, then every piece of clothing with **one clear colour each**.
- Choose clearly different colours for skin, hair and clothes. Beige trousers next to light skin are hard to tell apart.
- Long hair: write `falling behind the shoulders`. Hair on the arms is the hardest case.
- Write `no weapon, no backpack`. Capes, bags and wide sleeves are better left out of the first try.
- Left and right should look the same: the side view is used for both sides.
- Use the largest picture the generator offers. The tested ones are about 2700 pixels wide.
