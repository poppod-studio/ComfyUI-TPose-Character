# ภาพต้นแบบ

[English](picture.md)

ใช้ภาพเดียวที่มีตัวละครตัวเดียวกันเต็มตัวสามมุม ตัวละครจะดีได้เท่ากับภาพนี้เท่านั้น จึงควรเทียบกับตัวอย่างก่อนเริ่มรัน

![ภาพที่ใช้ได้](images/sheet_guide.jpg)

| | สิ่งที่ต้องมี | เพราะอะไร |
|---|---|---|
| **1 2 3** | มุมหน้า ข้าง หลัง เรียงตามนี้ ภาพข้างต้องหันข้างตรงๆ จะหันขวาหรือซ้ายก็ได้ | ระบบจับคู่มุมตามลำดับ |
| **4** | ท่า T-pose กางแขนตรงระดับไหล่ **ในภาพข้างด้วย** ใช้ A-pose ที่แขนไม่ติดตัวก็ได้ | แขนที่ติดตัวจะกลายเป็นชิ้นเดียวกับลำตัว ส่วนแขนที่ต้องยกขึ้นจะทำให้ผ้าตรงไหล่ยืด |
| **5** | สูงเท่ากัน เท้าอยู่แนวเดียวกัน | ระบบวัดแต่ละมุมเทียบกัน |
| **6** | เว้นช่องว่างระหว่างตัวให้กว้าง | ถ้าแตะกันจะแยกตัวไม่ออก |
| **7** | มีช่องว่างระหว่างขา | ไม่อย่างนั้นขาจะติดเป็นชิ้นเดียว |
| | พื้นขาวล้วน ไม่มีเงาที่พื้น แสงเรียบ | ระบบตัดตัวละครออกจากพื้นด้วยสี และแสงเงาในภาพจะติดไปใน texture |

ภาพตัวอย่างคือไฟล์ [example_workflows/tpose_sheet.jpg](../example_workflows/tpose_sheet.jpg)

## ภาพที่มักผิด

โปรแกรมสร้างภาพมักพลาดแบบนี้ ช่องกลางคือสิ่งที่ node *T-Pose Sheet* ทำจริงเมื่อเจอภาพนั้น **แบบ C ต้องดูเอง**

![ภาพที่มักผิด](images/sheet_mistakes.jpg)

| | ผิดตรงไหน | node ทำอะไร | ประโยคที่เติมใน prompt |
|---|---|---|---|
| **A** | ตัวละครแตะกัน | หยุด | `Leave a wide empty white gap between the three figures. The hands must not reach the next figure.` |
| **B** | ภาพข้างหันเฉียงมาทางกล้อง | ทำต่อและเตือน | `The middle figure is a strict 90-degree side profile: only one eye visible, the chest points at the right edge of the image.` |
| **C** | หน้ากับหลังเป็น T-pose แต่ภาพข้างแขนห้อย | **ทำต่อโดยไม่เตือน** ทั้งที่ภาพสามมุมขัดกันเอง | `In the side view the arm is raised too: the near arm points straight at the camera, so only the hand and the end of the sleeve are visible. No arm hangs down.` |
| **D** | มีตัวหนึ่งเล็กกว่า | ทำต่อและเตือน | `All three figures have exactly the same height: tops of the heads on one line, feet on one line.` |
| **E** | พื้นเทาหรือมีเงาที่พื้น | ทำต่อและเตือน จะมีขอบเทาติดรอบตัว | `Pure white #FFFFFF background, no floor, no gradient, no shadow.` |
| **F** | แขนห้อยลง | ถ้าแขนห่างจากตัวชัดเจนจะยกขึ้นให้ แต่ไหล่จะยืด ถ้าติดตัวจะหยุด | `Strict T-pose: both arms horizontal at shoulder height, straight elbows.` |

ประโยคเหล่านี้เป็นคำแนะนำ โปรแกรมสร้างภาพไม่ได้ทำตามเสมอไป และหลายครั้งสร้างภาพใหม่เร็วกว่าแก้ภาพเดิม

## Prompt แบบแสงเงานุ่ม

คัดลอกทั้งหมด แล้วเปลี่ยนเฉพาะบรรทัดที่ขึ้นต้นด้วย `Character:` ถ้าเป็นผู้ใหญ่ ให้เปลี่ยนท้ายย่อหน้าแรกจาก `toy render` เป็น `game character render`

```text
Character turnaround sheet, 16:9, three full-body views of the same character in one row: front view, side view, back view. The side view is a strict 90-degree profile facing the right edge of the image. Strict T-pose in all three views: both arms stretched straight out sideways at shoulder height, palms down, legs slightly apart. In the side view the near arm points straight at the camera. All three figures have exactly the same height, feet on the same line, wide empty gaps between them, nothing touching or cropped. Pure white background, no floor, no shadow, no text. Soft even studio light, orthographic view, clean stylized 3D toy render.
Character: cute chibi boy with a big head, short curly black hair, dark brown skin, bright blue long-sleeved hoodie with the hood down and an orange stripe across the chest, green long trousers, purple sneakers.
```

ถ้าโปรแกรมแนบภาพอ้างอิงได้ ให้แนบ[ภาพตัวอย่าง](../example_workflows/tpose_sheet.jpg) แล้วขึ้นต้น prompt ด้วย `Use the attached image only as a reference for layout, pose and rendering style. Create a new character.`

### ตัวอย่าง

นี่คือ prompt จริง ภาพที่ได้จริง และตัวละครที่เสร็จแล้ว ตั้ง **picture** และ **style** เป็น `smooth` ทั้งคู่

**ผมสั้น แขนสั้น ขาสั้น**

![ผมสั้น แขนสั้น ขาสั้น](images/example_blonde.jpg)

```text
Character: cute chibi girl with a big head, short golden blonde bob hair, light skin, teal short-sleeved t-shirt with a yellow star on the chest, dark blue knee-length shorts, bare forearms and lower legs, red sneakers.
```

**เสื้อฮู้ดกับขายาว**

![เสื้อฮู้ดกับขายาว](images/example_hoodie.jpg)

```text
Character: cute chibi boy with a big head, short curly black hair, dark brown skin, bright blue long-sleeved hoodie with the hood down and an orange stripe across the chest, green long trousers, purple sneakers.
```

**ผมยาวกับกระโปรง**

![ผมยาวกับกระโปรง](images/example_skirt.jpg)

```text
Character: cute chibi girl with a big head, long straight reddish-brown hair falling behind the shoulders to the middle of the back, light tan skin, green long-sleeved blouse, knee-length purple pleated skirt with a gold hem, dark grey knee socks, brown shoes.
```

**สัดส่วนผู้ใหญ่**

![สัดส่วนผู้ใหญ่](images/example_adult.jpg)

```text
Character: stylized adult male adventurer, about six heads tall with a normal-sized head, short brown hair and a short brown beard, medium skin, dark green jacket with sleeves rolled to the elbows, brown leather belt, blue trousers, tall brown boots, no weapon, no backpack.
```

**หุ่นยนต์**

![หุ่นยนต์](images/example_robot.jpg)

```text
Character: cute chibi robot with a big rounded head, orange and dark blue matte metal body, two round glowing cyan eyes, short antenna on top of the head, round shoulder and elbow joints, simple mitten hands, chunky blue feet.
```

## Prompt แบบ low poly

สำหรับภาพที่หน้าตาเป็นเกม low poly อยู่แล้ว ให้ตั้ง **picture** ที่ *T-Pose Sheet* และ **style** ที่ *Build Character* เป็น `low poly`

```text
Character turnaround sheet, 16:9, three full-body views of the same character in one row: front view, side view, back view. The side view is a strict 90-degree profile facing the right edge of the image. Strict T-pose in all three views: both arms stretched straight out sideways at shoulder height, palms down, legs slightly apart. In the side view the near arm points straight at the camera. All three figures have exactly the same height, feet on the same line, wide empty gaps between them, nothing touching or cropped. Pure white background, no floor, no shadow, no text.
Style: stylized low-poly 3D game character, flat shaded, large clean polygon facets with hard edges, simple chunky shapes, one solid flat color per material, no texture, no gradients, no fabric pattern, no fine wrinkles, no wireframe lines. Hair is a few big solid angular chunks. Hands are simple mitten-like blocks with a separate thumb. Simple face: small flat eyes, thick eyebrows, simple nose, small flat mouth. Soft even light, very low contrast between facets, no glossy highlights, orthographic view.
Character: adult woman with normal proportions, dark brown hair shaved at the sides and tied in a short high ponytail, one long blonde strand on each side of the face, tan skin, short white and grey jacket with teal trim, grey crop top, dark navy trousers with teal side stripes, grey belt and knee pads, black wrist guards, dark grey boots.
```

ถ้าแนบภาพอ้างอิง ให้ขึ้นต้นด้วย `Use the attached image only as a reference for layout and pose, not for style. Create a new character.`

### ตัวอย่าง

บรรทัดชุดนี้เป็นการ**บรรยาย**ภาพ ไม่ใช่ prompt เดิมที่ใช้สร้างภาพ ผลที่ได้จึงจะต่างจากภาพมากกว่าชุดบน

**ผมหางม้า แจ็กเก็ตเปิด มีแถบสี**

![ผมหางม้า แจ็กเก็ตเปิด มีแถบสี](images/example_punk.jpg)

```text
Character: adult woman with normal proportions, dark brown hair shaved at the sides and tied in a short high ponytail, one long blonde strand on each side of the face, tan skin, short white and grey jacket with teal trim, grey crop top, dark navy trousers with teal side stripes, grey belt and knee pads, black wrist guards, dark grey boots.
```

**แว่น หน้ากาก และเป้ใบเล็ก**

![แว่น หน้ากาก และเป้ใบเล็ก](images/example_pilot.jpg)

```text
Character: adult man with normal proportions, short dark grey spiky hair, tan skin, orange goggles with a red strap, grey gas mask, red hooded jacket with a white and orange chest plate, small red backpack, grey trousers with red side panels, dark red gloves, tall light grey boots.
```

**ท่า A-pose ผมปัดไปข้างเดียว**

![ท่า A-pose ผมปัดไปข้างเดียว](images/example_ranger.jpg)

```text
Character: adult woman with normal proportions, long dark brown hair swept over one shoulder, light skin, cream sleeveless vest with a high collar over a dark brown top, red waist sash, brown trousers, grey belt with small pouches, long dark grey gloves, tall dark grey boots.
```

## เขียนบรรทัดตัวละครเอง

- เรียงจากรูปร่าง ผม ผิว แล้วบอกเสื้อผ้าทีละชิ้น **ชิ้นละหนึ่งสีที่ชัดเจน**
- เลือกสีผิว ผม และเสื้อผ้าให้ต่างกันชัด กางเกงสีเบจกับผิวขาวแยกยาก
- ผมยาวให้เขียนว่า `falling behind the shoulders` ผมที่พาดบนแขนเป็นกรณีที่ยากที่สุด
- เขียน `no weapon, no backpack` ไว้ด้วย ครั้งแรกยังไม่ควรมีผ้าคลุม กระเป๋า หรือแขนเสื้อกว้าง
- ซ้ายกับขวาควรเหมือนกัน เพราะใช้ภาพข้างภาพเดียวกับทั้งสองฝั่ง
- ใช้ภาพใหญ่ที่สุดที่โปรแกรมทำได้ ภาพที่ทดสอบกว้างราว 2700 พิกเซล
