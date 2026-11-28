# Train arrivals on retired track in London

When a line changes, a moving train can finish traversing its former rail. Its current line number and displayed route can therefore omit the station it is approaching. The train's position, heading, and the previous visible routes identify that station. [Track geometry](../../crates/metro-core/src/game/geometry.rs) · [Passenger journey selection](../../crates/metro-core/src/game/journeys/mod.rs)

## Visible evidence

The frozen urgency actor played 60 London Normal training cities under rules v3, seeds 3510001–3510060. Decisions were 60 ticks apart. Each recording retained every observation in approximately the last 7,200 ticks and a sample of earlier observations. The figures below describe these late, densely observed portions of the games. [Per-city counts and model coefficients](occupied-train-arrivals-london-v3.json)

We counted increases in visible onboard passengers of each destination shape between consecutive observations. Each counted locomotive kept its public ID, line number, and displayed stop sequence over that interval. The passenger audit required 20 consecutive observations to establish recent track history.

| Connection to the newly visible passenger's destination shape | Passenger increases |
| --- | ---: |
| On the train's current line | 9,254 |
| One transfer on visible active lines | 122 |
| Further transfers on visible active lines | 2 |
| Outside the connected component of visible active lines | 4,108 |
| **Total** | **13,486** |

For each train, we retained the station pairs that had belonged to its line in the previous 1,800 ticks. We projected the train's position onto each pair's rounded track. A retired track was eligible within 14 world units when the absolute cosine between train direction and track tangent was at least 0.72. We ranked eligible tracks by perpendicular distance, heading error, and age, then used the heading to select the forward endpoint. For 4,051 of the 4,108 passenger increases outside the visible active network, the forward endpoint of the highest ranked retired track had the passenger's destination shape. The backward endpoint matched zero. Counting increases in visible glyphs can miss passengers who board and leave between observations. [Per-city passenger counts](occupied-train-arrivals-london-v3.json)

## Predicting an arrival

We marked a public approach when a train moved from more than 35 world units away from a station into a 20-unit radius. We compared each approach with up to five preceding one-second observations of the same train on the same line. We discarded discontinuous observations and position jumps above 150 units. The tracker included both current and recent track, accepted offsets up to 16 units, and favored a consistent track and heading across successive observations. The current-route comparison chose the displayed stop ahead that minimized distance divided by alignment with the train's heading.

| Lead time | Observations | Correct station using recent track | Correct station using current forward stop |
| --- | ---: | ---: | ---: |
| 1 second | 4,877 | 85.0% | 22.1% |
| 2 seconds | 4,866 | 84.9% | 26.8% |
| 3 seconds | 4,851 | 84.8% | 35.2% |
| 4 seconds | 4,823 | 84.7% | 47.3% |
| 5 seconds | 4,362 | 83.1% | 53.9% |

A ridge regression fitted to the first 40 training cities estimated the observation time of arrival from public distance along the inferred rail, recent visible speed, and carriage count. On 6,690 observations from the remaining 20 cities with a correctly projected endpoint, mean absolute error was 0.379 seconds. Extrapolating distance at 65 world units per second yielded 0.782 seconds. The measurements overlap within a train's approach and use one-second observations of station proximity. [Per-city arrival counts, error sums and coefficients](occupied-train-arrivals-london-v3.json)

## Predicting whether a requested train will reach its pickup

The same recordings supplied 727 accepted locomotive moves with a consecutive public follow-up. We looked for the train on the requested line near the pickup, either within 22 units of the station or within 110 units while aligned with the requested segment. We observed 285 placements. In 441 cases the requested segment had disappeared before a placement became visible. The first observed disappearance came within two seconds in 192 cases and within four seconds in 348. One request was still unresolved at 12 seconds. [Counts by city](occupied-train-arrivals-london-v3.json)

A logistic model predicted timely placement from the train's load, line, distance to the requested pickup, recent orders, platform demand and route edit. A second fit included the inferred live rail, its direction, proximity to its real endpoint, the passengers due to alight there, and the queue that might receive the others when the locomotive transfers. We fitted both models on 452 requests from the first 40 cities and tested them on 275 requests from the remaining 20.

| Time allowed | Placements observed in time | Brier score with current route | Brier score with track history | ROC AUC with current route | ROC AUC with track history |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 seconds | 85 | 0.146 | 0.114 | 0.832 | 0.910 |
| 4 seconds | 108 | 0.181 | 0.138 | 0.775 | 0.884 |
| 8 seconds | 122 | 0.197 | 0.159 | 0.755 | 0.848 |

The table measures placement predictions on requests the frozen actor actually issued. These labels include the effect of later route edits by that actor. [Evaluation summary](occupied-train-arrivals-london-v3.json)

## Keeping an outstanding pickup request alive on rules v3

We captured the last six decisions in each of 16 additional training cities where the dispatcher proposed to erase a rail that a locomotive had been sent to. Each decision occurred after 650 delivered passengers and at least 720 ticks after the previous sample. From each saved position we replayed the unchanged dispatcher to natural overcrowding and verified its terminal score and tick against the original game. In the alternatives the dispatcher could continue other work while it kept the requested rail for at most three or ten seconds, releasing it earlier if the train arrived. [Controlled outcomes and development scores](occupied-train-arrivals-london-v3.json)

Ten-second protection improved the terminal score in 41 of 96 cases, tied in 18 and reduced it in 37. The observed changes ranged from −97 to +385. On training seed 3545001, at tick 55,860, simply waiting one decision gave the same 1,457 final deliveries as ordinary dispatch. Keeping the requested rail for up to three seconds yielded 1,637 and allowing up to ten yielded 1,842. A full replay from an empty city reproduced 1,842. The correlation of the ten-second score change with the final score change across all 96 cases was 0.21.

A policy trained to choose one such intervention after 1,300 deliveries averaged 1,591.9375 over 16 complete development games. The same dispatcher without that intervention averaged 1,593.9375. Another policy acted at the first conflict when a public-state model predicted at most 200 remaining deliveries. On 11 fresh training cities with the conflict selected prospectively, it lost 20.91 deliveries on average. These scores describe the v3 transfer rules and the fixed 60-tick dispatcher. [Per-city comparisons](occupied-train-arrivals-london-v3.json)
