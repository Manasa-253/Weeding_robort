# Search for other onion fields

24 November 2026. Searched Hugging Face, Zenodo, Mendeley Data, Figshare, DataCite,
Kaggle, GitHub, and the web.

**No second openly licensed, labelled, top-down onion field was found.** The closest
usable match is leek, a relative of onion with similar young foliage.

| Dataset | License | Content | Decision |
|---|---|---|---|
| [Vegetable Crops Dataset (VCD)](https://doi.org/10.17632/d7kbzjr83k.1) | CC BY 4.0 | 2,801 images of bean, leek, and maize at 2 to 5 weeks, with plant boxes and stem points. The 12 leek samples viewed are top-down with small unlabelled weeds. | **Use.** Allows commercial use with credit. Boxes only, no weed labels. |
| [Lincoln Onions 2017](https://lcas.lincoln.ac.uk/wp/research/data-sets-software/crop-vs-weed-discrimination-dataset/) | CC BY-NC-SA 3.0 | 20 masked onion images | In use. Non-commercial. |
| Lincoln Carrots 2017 (same page) | CC BY-NC-SA 3.0 | 20 masked carrot images, different field and date, same method | Maybe, for weed variety. Non-commercial. |
| [Roboflow "adventices oignons"](https://universe.roboflow.com/weedaiyolo/adventices-oignons) | Search result says CC BY 4.0 | Name means "onion weeds" | **Check by hand.** The site refused automated access, so contents are unverified. |
| [Roboflow "Onion/Potatoes/Parnish weeds"](https://universe.roboflow.com/lg519-ic-ac-uk/onion-potatoes-parnish-weeds) | Search result says CC BY 4.0 | Unknown | Check by hand. Unverified. |
| [Image Safari](https://huggingface.co/datasets/Project-AgML/image_safari_crop_weed_segmentation) | CC BY-SA 4.0 | 2,114 masked images, 16 crops, no onion | Maybe, for weed variety. |
| [Latvia crops and weeds](https://data.mendeley.com/datasets/nj4vtk4tt6/1) | CC BY 4.0 on the Hugging Face copy | Downloaded: 7,442 weed and 411 crop boxes, no species | Reject. Onion cannot be identified. |
| [OnionFoliageSET](https://doi.org/10.5281/zenodo.10995125) | CC BY 4.0 | Aerial plots of green onion | Reject. Wrong scale. |
| [Image Dataset of Red and White Onion Bulbs and Leaves](https://data.mendeley.com/datasets/42bcyncfhy) | CC BY 4.0 | 16,300 bulb and leaf images, no boxes or masks mentioned | Reject. Not field scenes. |
| CropAndWeed | Custom non-commercial | Crop and weed images | Reject. Onion not confirmed. |
| WE3DS, PhenoBench, weed_crop_detection, weed_segmentation_france | Various | Other crops | Reject. No onion mentioned. |

The Hugging Face copy of Lincoln Onions lists CC BY-NC-SA 4.0. The original page says
3.0 Unported. Treat the original as correct.

## Using VCD leek

1. Split by recording session or folder, never by frame.
2. Make draft masks: green pixels inside leek boxes are crop, outside are possible weed.
   These are **weak labels**. They need a manual check, because a weed inside a box
   becomes crop and any leek the annotators missed becomes weed.
3. Hold out whole sessions as a second-field test.
4. Keep Lincoln's result separate. Leek results show transfer to leek, not to onion.

## Transfer test: fold 4 onion model on leek, no retraining

594 of 601 images passed the draft quality check. Frame-edge fix off. Twenty overlays
outside the 22 used to develop the drafting were viewed: leek outlines looked good,
about two loose leek leaves were marked as weed.

| Session | Images | Targets | On leek | On drafted weed | On soil label | On ignored | Leek points open |
|---|---|---|---|---|---|---|---|
| 2019-07-03 Liposthey | 227 | 475 | 7 | 149 | 280 | 39 | 360 / 87,208 |
| 2021-03-29 Liposthey | 205 | 403 | 1 | 2 | 346 | 54 | 188 / 56,953 |
| 2021-05-24 Bordeaux | 52 | 163 | 2 | 4 | 121 | 36 | 214 / 10,547 |
| 2021-07-20 Lanxade | 110 | 370 | 9 | 13 | 305 | 43 | 780 / 24,256 |
| Total | 594 | 1,411 | 19 (1.3%) | 168 (12%) | 1,052 (75%) | 172 (12%) | 1,542 / 178,964 (0.9%) |

With the frame-edge fix on: 1,339 targets, 18 on leek, 171 on drafted weed, 994 on soil
label, 156 ignored, and 1,380 / 178,964 leek points open. It changes little here.

Leek protection carries over well; weed targeting does not. Small weeds and robot parts
are often unlabelled, so some soil-label targets may be real weeds or rig parts. The
first version of the unfamiliar-field check would have held all 594 images.
