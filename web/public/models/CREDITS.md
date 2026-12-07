# 3D Model Credits

All models come from Sketchfab. Their details were checked against the Sketchfab API on 2026-11-24. The demo's buildings are not a model: they are generated in code (`web/public/demo/buildings.js`, `architecture.js` and `facades.js`).

## 2019 Lamborghini Urus (ego vehicle)

| | |
| :--- | :--- |
| **File** | `2019_lamborghini_urus.glb` |
| **Title** | "2019_lamborghini_urus" |
| **Author** | 007 ([@tangwang920](https://sketchfab.com/tangwang920)) |
| **Source** | https://sketchfab.com/3d-models/2019-lamborghini-urus-430b9988ecda41a2a732e0be6b2edfbe |
| **License** | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |
| **Changes** | None to the file. At runtime the demo does the following: it re-centres, re-orients and scales the model to 5.11 m; it puts the road wheels on steer and spin pivots; and it cuts the steering wheel out of the interior mesh so the wheel can turn. |

Attribution:

> "2019_lamborghini_urus" by 007 (@tangwang920), https://sketchfab.com/3d-models/2019-lamborghini-urus-430b9988ecda41a2a732e0be6b2edfbe, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Rescaled and rigged at runtime.

The license covers the author's copyright in the 3D model. It does not grant any rights to the Lamborghini name, logos or vehicle design, which belong to their owners. The model is used here only for non-commercial academic visualization.

## Renault Clio Moschino (all other vehicles)

| | |
| :--- | :--- |
| **File** | `renault_clio_moschino.glb` |
| **Title** | "RENAULT CLIO MOSCHINO" |
| **Author** | farins ([@farins](https://sketchfab.com/farins)) |
| **Source** | https://sketchfab.com/3d-models/renault-clio-moschino-bdf95d3a877141209bd05d5a8c490472 |
| **License** | Sketchfab Free Standard. Its terms are in the [Sketchfab license agreement](https://sketchfab.com/licenses). |
| **Changes** | None to the file. At runtime the demo re-centres, re-orients and scales the model to 4.06 m. In this model the four road wheels share one mesh per part. The demo splits those meshes into one mesh per wheel so each wheel can spin and steer. The steering wheel does not move. |

Attribution:

> "RENAULT CLIO MOSCHINO" by farins (@farins), https://sketchfab.com/3d-models/renault-clio-moschino-bdf95d3a877141209bd05d5a8c490472, Sketchfab Free Standard license (https://sketchfab.com/licenses). Rescaled and rigged at runtime.

Before publishing this `.glb`, note how this license differs from CC BY. Section 2.2(b) of the Sketchfab license agreement says the licensee may not "distribute or otherwise make available the Licensed Material as a stand-alone file". The model can be used inside the demo. Committing the file to a public repository, or serving it where it can be downloaded on its own, conflicts with that clause. The license does not grant any rights to the Renault or Moschino names, logos or vehicle design, which belong to their owners.

## New York Buildings (no longer used)

The demo used this model for its buildings until they were replaced by procedural ones. The file is still in this folder; its credit stays here for as long as the file does.

| | |
| :--- | :--- |
| **File** | `new_york_buildings.glb` |
| **Title** | "New York Buildings" |
| **Author** | sumitmangela ([@sumitmangela](https://sketchfab.com/sumitmangela)) |
| **Source** | https://sketchfab.com/3d-models/new-york-buildings-e7922fe0f7b14ed786f84529f9217dac |
| **License** | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |
| **Changes** | None to the file. At runtime the demo does the following: it splits the model into its 19 buildings; it drops a few stray slivers of geometry that lie outside the One World Trade Center footprint; it scales each building to a target height; and it places copies of the buildings across the city blocks. Landmarks are built at about half their real height. |

Attribution:

> "New York Buildings" by sumitmangela (@sumitmangela), https://sketchfab.com/3d-models/new-york-buildings-e7922fe0f7b14ed786f84529f9217dac, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Split, rescaled and repeated at runtime.

The license covers the author's copyright in the 3D model. It does not grant any rights to the buildings' names or designs, such as the Empire State Building or the Chrysler Building, which belong to their owners. The model is used here only for non-commercial academic visualization.

## Man In Suit (pedestrians)

| | |
| :--- | :--- |
| **File** | `man_in_suit.glb` |
| **Title** | "Man In Suit" |
| **Author** | jetsu ([@jetsu](https://sketchfab.com/jetsu)) |
| **Source** | https://sketchfab.com/3d-models/man-in-suit-7668c90721144544b3a929edf9eeac9c |
| **License** | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |
| **Changes** | None to the file. At runtime the demo does the following: it drops the floor disc; it merges the parts into one mesh coloured with the original material colours; it scales the figure to 1.78 m; it gives the suit one of six dark tones per person; and it animates a walk cycle in the vertex shader. |

Attribution:

> "Man In Suit" by jetsu (@jetsu), https://sketchfab.com/3d-models/man-in-suit-7668c90721144544b3a929edf9eeac9c, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Recoloured, rescaled and animated at runtime.

## Private jet (fly-over)

| | |
| :--- | :--- |
| **File** | `private_jet.glb` |
| **Title** | "private jet" |
| **Author** | Muyaya Concept ([@muyayaconcept](https://sketchfab.com/muyayaconcept)) |
| **Source** | https://sketchfab.com/3d-models/private-jet-171d50af73be41cbac7e3cbbc560b227 |
| **License** | [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) |
| **Changes** | None to the file. At runtime the demo turns the model to face its direction of travel, flies it along the street the ego is on, 25 m above the tallest building beneath it (at least 70 m), and fades it with distance. |

Attribution:

> "private jet" by Muyaya Concept (@muyayaconcept), https://sketchfab.com/3d-models/private-jet-171d50af73be41cbac7e3cbbc560b227, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Animated at runtime.
