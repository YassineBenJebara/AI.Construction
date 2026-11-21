# Shared data model (agree on this before coding)

## Item (one LV position)
| field | example |
|---|---|
| oz | 02.03.0010 |
| short_text | Ortbeton Decke C30/37 |
| long_text | Stahlbetondecke, XC1 ... |
| qty | 120.0 |
| unit | m3 |
| type | normal / optional (Bedarf) / alternative / lump_sum |
| section | 02.03 |

## Risk (one finding)
| field | example |
|---|---|
| id | R-007 |
| oz | 02.0010 (or null if missing item) |
| stage | 1 simple / 2 completeness / 3 text |
| title | Soil class not specified |
| reason | Excavation item without soil class |
| cost_if_happens_eur | 36000 |
| probability | 0.2 |
| exposure_eur | 7200 (= cost × probability) |
| obvious | true/false |
| tag | ask / price_in / document / flag |
| question | "Please state the soil class ..." |
| status | open / approved / dismissed |

## Tender
| field | example |
|---|---|
| submission_deadline | 2026-12-10 |
| question_deadline | 2026-12-03 |
