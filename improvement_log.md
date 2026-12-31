# Crossword Self-Improvement Log

**Selected Final Policy**: `v4` (lowest played loss = `1` in Round 5 on `2026-12-28`).

> Final policy is v4 (lowest loss=1 in Round 5 on 2026-12-28), selected strictly from policies that were actually played (v0..v4). v5 was produced by reflecting after Round 5 and was not played.

## Round-by-Round Summary

| Round | Date | Policy | Sports | Ent | CA | Loss | Candidate Labels | Achieved Mix | Relaxations |
|---:|---|---|---|---|---|---:|---|---|---|
| 1 | 2026-12-20 | v0 | 0/8* | 4/8 | 5/8 | 6 | E:22 M:9 N:21 | E:3 M:2 N:3 | none |
| 2 | 2026-12-21 | v1 | 2/8* | 6/8 | 5/8 | 3 | E:22 M:2 N:18 | E:4 M:0 N:4 | Relaxed difficulty mix by 2 word(s) from {'easy': 3, 'medium': 2, 'news_only': 3} to {'easy': 4, 'medium': 0, 'news_only': 4} |
| 3 | 2026-12-22 | v2 | 3/8* | 7/8 | 6/8 | 3 | E:26 M:5 N:12 | E:4 M:1 N:3 | Relaxed difficulty mix by 1 word(s) from {'easy': 3, 'medium': 2, 'news_only': 3} to {'easy': 4, 'medium': 1, 'news_only': 3} |
| 4 | 2026-12-23 | v3 | 3/8* | 4/8 | 2/8 | 6 | E:16 M:8 N:15 | E:4 M:2 N:2 | none |
| 5 | 2026-12-28 | v4 | 6/8 | 4/8 | 5/8 | 1 | E:20 M:7 N:11 | E:4 M:1 N:3 | Relaxed topic quota by 1 word(s) from {'sports': 3, 'entertainment': 3, 'current_affairs': 2} to {'sports': 2, 'entertainment': 3, 'current_affairs': 3}; Relaxed difficulty mix by 1 word(s) from {'easy': 3, 'medium': 2, 'news_only': 3} to {'easy': 4, 'medium': 1, 'news_only': 3} |

*`*` indicates persona hit consecutive-miss limit (`gave_up=true`).*

## Round 1 — 2026-12-20 (`v0`)

- **Words solved**: sports_fan=0/8, entertainment_fan=4/8, current_affairs_fan=5/8 | **Loss**: `6`
- **Candidate difficulty labels**: `{"easy": 22, "medium": 9, "news_only": 21}`
- **Puzzle achieved mix**: `{"easy": 3, "medium": 2, "news_only": 3}`
- **Relaxations**: None
- **Previous prediction**: N/A (initial round)
- **Diagnosis**: Sports fan completely failed (0/8) due to excessive difficulty and zero solved words, while entertainment and current affairs performed decently (4 and 5 solved). Sports directness needs to increase to help the sports fan.
- **Exact policy diff (`v0` -> `v1`)**: `{"clue_directness": {"from": {"sports": 3, "entertainment": 3, "current_affairs": 3}, "to": {"sports": 4, "entertainment": 3, "current_affairs": 3}}}`
- **Reasons**:
  - Increase sports clue directness to make sports clues more accessible and help the struggling sports fan solve words.
- **Predicted effect on next round**: sports=up, entertainment=same, current_affairs=same (Sports fan gets closer to the target range of 5-6 solved words.)

## Round 2 — 2026-12-21 (`v1`)

- **Words solved**: sports_fan=2/8, entertainment_fan=6/8, current_affairs_fan=5/8 | **Loss**: `3`
- **Candidate difficulty labels**: `{"easy": 22, "medium": 2, "news_only": 18}`
- **Puzzle achieved mix**: `{"easy": 4, "medium": 0, "news_only": 4}`
- **Relaxations**: Relaxed difficulty mix by 2 word(s) from {'easy': 3, 'medium': 2, 'news_only': 3} to {'easy': 4, 'medium': 0, 'news_only': 4}
- **Previous prediction**: partial (2/3): sports_fan: pred=up actual_delta=+2 (hit), entertainment_fan: pred=same actual_delta=+2 (miss), current_affairs_fan: pred=same actual_delta=+0 (hit)
- **Diagnosis**: Sports fan solved only 2 words due to high difficulty on news-only items. Entertainment and current affairs fans performed well (6 and 5). We need to make sports clues more direct to help the sports fan reach the target of 5.
- **Exact policy diff (`v1` -> `v2`)**: `{"clue_directness": {"from": {"sports": 4, "entertainment": 3, "current_affairs": 3}, "to": {"sports": 5, "entertainment": 3, "current_affairs": 3}}}`
- **Reasons**:
  - Increase sports clue directness to 5 so the sports fan can solve more news-only sports clues.
- **Predicted effect on next round**: sports=up, entertainment=same, current_affairs=same (Sports fan improves performance while others remain stable.)

## Round 3 — 2026-12-22 (`v2`)

- **Words solved**: sports_fan=3/8, entertainment_fan=7/8, current_affairs_fan=6/8 | **Loss**: `3`
- **Candidate difficulty labels**: `{"easy": 26, "medium": 5, "news_only": 12}`
- **Puzzle achieved mix**: `{"easy": 4, "medium": 1, "news_only": 3}`
- **Relaxations**: Relaxed difficulty mix by 1 word(s) from {'easy': 3, 'medium': 2, 'news_only': 3} to {'easy': 4, 'medium': 1, 'news_only': 3}
- **Previous prediction**: true (3/3): sports_fan: pred=up actual_delta=+1 (hit), entertainment_fan: pred=same actual_delta=+1 (hit), current_affairs_fan: pred=same actual_delta=+1 (hit)
- **Diagnosis**: Sports fan underperformed with 3 solves due to high difficulty on news_only/headline items and giving up early. Entertainment fan is slightly above target at 7 solves, while current_affairs fan is on target at 6.
- **Exact policy diff (`v2` -> `v3`)**: `{"difficulty_mix": {"from": {"easy": 3, "medium": 2, "news_only": 3}, "to": {"easy": 4, "medium": 2, "news_only": 2}}}`
- **Reasons**:
  - Increase easy answers to help the struggling sports fan reach the target of 5 solves.
- **Predicted effect on next round**: sports=up, entertainment=same, current_affairs=same (Sports fan improves to target solve count, others remain stable.)

## Round 4 — 2026-12-23 (`v3`)

- **Words solved**: sports_fan=3/8, entertainment_fan=4/8, current_affairs_fan=2/8 | **Loss**: `6`
- **Candidate difficulty labels**: `{"easy": 16, "medium": 8, "news_only": 15}`
- **Puzzle achieved mix**: `{"easy": 4, "medium": 2, "news_only": 2}`
- **Relaxations**: None
- **Previous prediction**: false (0/3): sports_fan: pred=up actual_delta=+0 (miss), entertainment_fan: pred=same actual_delta=-3 (miss), current_affairs_fan: pred=same actual_delta=-4 (miss)
- **Diagnosis**: Reverting to v1 base after regression. Sports and current affairs fans scored below target, needing better clue directness to boost solves.
- **Rollback**: Loss increased above best; applied next changes to `v1`
- **Exact policy diff (`v1` -> `v4`)**: `{"clue_directness": {"from": {"sports": 4, "entertainment": 3, "current_affairs": 3}, "to": {"sports": 5, "entertainment": 3, "current_affairs": 4}}}`
- **Reasons**:
  - Increase sports and current affairs clue directness to help struggling personas reach the target solve range.
- **Predicted effect on next round**: sports=up, entertainment=same, current_affairs=up (Targeted directness increases solves for lagging personas.)

## Round 5 — 2026-12-28 (`v4`)

- **Words solved**: sports_fan=6/8, entertainment_fan=4/8, current_affairs_fan=5/8 | **Loss**: `1`
- **Candidate difficulty labels**: `{"easy": 20, "medium": 7, "news_only": 11}`
- **Puzzle achieved mix**: `{"easy": 4, "medium": 1, "news_only": 3}`
- **Relaxations**: Relaxed topic quota by 1 word(s) from {'sports': 3, 'entertainment': 3, 'current_affairs': 2} to {'sports': 2, 'entertainment': 3, 'current_affairs': 3}; Relaxed difficulty mix by 1 word(s) from {'easy': 3, 'medium': 2, 'news_only': 3} to {'easy': 4, 'medium': 1, 'news_only': 3}
- **Previous prediction**: true (3/3): sports_fan: pred=up actual_delta=+3 (hit), entertainment_fan: pred=same actual_delta=+0 (hit), current_affairs_fan: pred=up actual_delta=+3 (hit)
- **Diagnosis**: Entertainment fan underperformed at 4/8 solved due to slightly high clue difficulty on their entertainment items. Sports and current affairs met targets.
- **Exact policy diff (`v4` -> `v5`)**: `{"clue_directness": {"from": {"sports": 5, "entertainment": 3, "current_affairs": 4}, "to": {"sports": 5, "entertainment": 4, "current_affairs": 4}}}`
- **Reasons**:
  - Increase entertainment directness slightly from 3 to 4 to help entertainment fan reach the target of 5 solved.
- **Predicted effect on next round**: sports=same, entertainment=up, current_affairs=same (All personas should now fall within the 5-6 solved target range.)
