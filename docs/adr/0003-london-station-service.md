# London passenger demand follows the game mode

Rules v3 apply each station's service multiplier to scheduled London passenger births in Endless and Creative. Normal and Extreme use the city and calendar scales directly. Rules v2 multiplied the demand of every London station by its service level in all four modes.

The reference was Mini Metro+ 1.10.0, build 94, on macOS arm64. Its installed `GameAssembly.dylib` has SHA-256 `26d6713768db4f758cff8f502fe03d6d24ca2878655e1acd67fcf5115aca34bf`. Its `global-metadata.dat` has SHA-256 `059e222e6c73f2c4116259ffc2f0bdd33b5841862411ddb8ac97326ec0fd834a`.

| Original method, image-relative address | Observed behavior |
| --- | --- |
| `Station.get_PeepSpawnScale`, `0x5bb704` | Computes the base spawn scale, then multiplies by the station's service only when the city enables that adjustment. |
| `City.get_DoesServiceAffectPeepSpawns`, `0x556e48`, and `Game.get_DoesServiceAffectPeepSpawns`, `0x2f2bec` | The latter evaluates `(mode & ~2) == 1`. The build's enum defines Classic as 0, Zen as 1, Extreme as 2 and Sandbox as 3. |
| `Clock.get_DayLength`, `0x5759ac`, and `Clock.GetHour`, `0x575930` | One simulated day takes 20 seconds. The clock maps the remainder within that day to 24 hours. |

Dinosaur Polo Club also described station crowding slowing passenger generation in Zen in an early developer discussion. The installed build supplies the mode test used here. [Developer discussion of Zen and Classic](https://steamcommunity.com/app/287980/discussions/0/35222218930366162/)

Snapshots and policy checkpoints carry a simulation rules version. The replay reader also checks that field in decision observations from older recordings. To compare the published rules-v2 policy on v3, run `python scripts/export_london_v3_reference.py SOURCE DESTINATION` and evaluate the resulting inference artifact. The script verifies the source checkpoint digest, copies its decision interval and checks every model tensor for equality. Training and evaluation scores remain attributed to their original rules.
