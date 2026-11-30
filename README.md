# Can a CNN Identify a Player's Offensive Archetype From His Shot Chart?

A shot chart shows where a player shoots. An archetype describes how he plays. This project tests whether a convolutional neural network (CNN) can tell a player's archetype from his shot chart alone.

**Project write-up:** [jackraible.com](https://jackraible.com) <!-- replace with the link to the project page -->

## Results

On 235 charts from 79 players the CNN never trained on:

| Method | Accuracy |
|---|---|
| Random guessing | 12.5% |
| Always guessing the most common archetype | 18.3% |
| **CNN** | **57.9%** |
| Random guessing (closest or second-closest archetype) | 25.0% |
| **CNN (closest or second-closest archetype)** | **77.9%** |

The CNN isn't seeded, so its accuracy changes a little each run. These numbers are from the run saved in the notebook.

I also took a 40-chart quiz against the CNN. I got 27.5% right, and the CNN got 55.0%. Its quiz answers are saved from an earlier run, so they don't match the table above exactly.

## How It Works

1. **Shot charts:** 1.06 million shots from five regular seasons (2020-21 to 2024-25) became 1,643 charts, one per player per season with at least 200 shots. Each chart is a 24x25 grid of shot counts in 2 ft squares.
2. **Archetypes:** players were grouped into eight offensive archetypes with k-means, using 11 playing-style stats such as usage, drives and post touches. Shot-location stats were left out, so the labels don't come from the same information the CNN sees.
3. **Train/test split:** every season of a player is in either the training set or the test set, never both.
4. **CNN:** two Conv2D and MaxPooling2D layers, then Dense layers, built with Keras.

**The eight archetypes:** heliocentric creator, high-usage scorer, secondary creator, all-around role player, off-ball scorer, spot-up specialist, post/elbow hub, and low-usage big.

## Limitations

- The archetypes come from k-means, so they're one way of grouping players, and some players fall between two groups.
- The test set is small, and some archetypes have only a few players in it.
- The charts show how much a player shoots as well as where.
- The archetypes were made using all players, including those in the test set, although the CNN never sees those stats.

## Files

| File | What it is |
|---|---|
| `nba_shot_chart_cnn.ipynb` | The full project, with outputs |
| `test_players.csv` | The players in the test set |
| `sample_100_players.csv` | 100 player-seasons with their two closest archetypes, used to check the labels |
| `quiz_results.csv` | My quiz answers and the CNN's answers, with the correct archetypes |

## Data

The data comes from the NBA stats website, collected with the [`nba_api`](https://github.com/swar/nba_api) Python package. It isn't included in this repository. To run the notebook, add these to the same folder:

- `nba_shots_2020_21.csv` to `nba_shots_2024_25.csv`: every regular-season shot attempt, from the `ShotChartDetail` endpoint
- `style_raw/`: player stats from the `LeagueDashPlayerStats` and `LeagueDashPtStats` endpoints (the notebook downloads these if they're missing)

The notebook has been run with Python 3.12 (TensorFlow 2.21). TensorFlow doesn't support every Python version, so use one that it supports.
