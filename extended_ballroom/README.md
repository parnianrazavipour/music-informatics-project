# Extended Ballroom

Our Ballroom experiment repeated on the Extended Ballroom dataset (Marchand and Peeters, 2016), with the same features, classifiers, folds and time-stretching as in the [main README](../README.md).

## Data

We use the 3,544 clips of the same eight dances as in Ballroom, with Slow waltz counted as Waltz. The audio links in the official download script no longer work, so the audio comes from the [Pliploop/AllTempo](https://github.com/Pliploop/AllTempo) mirror, checked against the MD5 hashes in the dataset metadata (6 files are missing there). Duplicates of the same song are kept in the same fold. The tempo range was chosen with the same check as for Ballroom, and it again gave 60 to 280 BPM.

## Feature sets

- Timbral: mean and standard deviation of 13 MFCCs, the zero-crossing rate and the spectral centroid (30 inputs)
- Rhythm: the cyclic tempogram (15), PLP confidence and alignment (2) and the subharmonic ratios (3)
- Tempo only: the estimated tempo `tau_hat`
- Tempo-free rhythm: the rhythm set with the shifted cyclic tempogram, where the strongest bin is moved to the first position so that the tempo class is removed
- Timbral + rhythm and Timbral + tempo-free rhythm: the two sets together

## Results

Macro-F1 in %, tuned Random Forest / SVM. Tempo effect = change when stretched − change in the round trip (stretched and then stretched back to the original tempo), in points.

| Feature set | Ballroom | Extended Ballroom | Extended, +10% tempo | Tempo effect, Ballroom | Tempo effect, Extended |
|---|---|---|---|---|---|
| Timbral | 48.0 / 48.9 | 50.7 / 53.8 | 47.7 / 49.3 | +2.1 / +2.0 | +4.5 / +6.4 |
| Rhythm | 81.8 / 82.9 | 82.6 / 83.9 | 14.6 / 14.9 | -27.3 / -29.6 | -32.1 / -29.8 |
| Tempo only | 64.8 / 65.3 | 64.6 / 65.5 | 11.5 / 15.3 | -29.2 / -37.3 | -33.9 / -35.3 |
| Tempo-free rhythm | 65.6 / 65.5 | 70.2 / 73.0 | 49.6 / 52.6 | +3.6 / +2.5 | +4.1 / +2.2 |
| Timbral + rhythm | 85.5 / 84.9 | 86.9 / 88.5 | 32.0 / 28.1 | -25.9 / -24.9 | -25.7 / -22.6 |
| Timbral + tempo-free rhythm | 74.7 / 77.8 | 76.0 / 79.9 | 65.4 / 67.0 | +2.5 / +2.3 | +2.4 / +3.5 |

![Macro-F1 under stretching and round trip](figures/stretch.png)

Ballroom (top) and Extended Ballroom (bottom), Random Forest. The dashed line is MFCC only (see below) and the dotted line is chance level.

![Macro-F1 drop when one feature family is shuffled](figures/importance.png)

Drop in macro-F1 when one feature family is shuffled, on Ballroom (top) and Extended Ballroom (bottom).

The results are close to those on Ballroom. The rhythm models lose about 30 points because of the tempo and rely mostly on the cyclic tempogram, while the tempo-free sets show no tempo effect. Grouping the folds by album changes the results by about 1 point. Trained on Ballroom and tested on Extended Ballroom, the rhythm models reach 77 to 78% and the timbral models 41 to 44%.

## MFCC only

We also added MFCC only as a baseline for the timbral cues, with the mean and standard deviation of the 13 MFCCs. A second version leaves out the first coefficient (MFCC 0), because it measures the loudness of each frame rather than the sound colour. Gouyon (2005) also left it out for this reason.

Macro-F1 in %, tuned Random Forest / SVM.

| Feature set | Ballroom | Extended Ballroom | Tempo effect, Ballroom | Tempo effect, Extended |
|---|---|---|---|---|
| MFCC only | 46.8 / 47.3 | 52.0 / 53.1 | +2.7 / +3.1 | +6.6 / +5.2 |
| MFCC only, without MFCC 0 | 46.7 / 45.6 | 48.2 / 50.1 | +0.8 / -0.1 | +1.0 / +1.0 |

Tempo effect = change when stretched − change in the round trip (stretched and then stretched back to the original tempo), in points.

![MFCC only with and without MFCC 0 under stretching and round trip](figures/mfcc.png)

Timbral, MFCC only and MFCC only without MFCC 0 on Ballroom (top) and Extended Ballroom (bottom), Random Forest.

With all 13 coefficients the tempo effect is small but positive, which means the round trip lowers the results more than the stretching does. Each pass of the stretching lowers MFCC 0 by about half a standard deviation at every stretch rate, while the other coefficients barely change, and the round trip stretches twice. Without MFCC 0 both conditions lose about the same and the tempo effect is close to zero, as expected for features that cannot see the beat.

The round trip alone costs the timbral set about 3 to 4 points on Ballroom but 7 to 11 points on Extended Ballroom, and MFCC only behaves the same way. Without MFCC 0 the round trip costs only about 1 point on both datasets, so this loss comes mostly from MFCC 0. To see how much of it comes from the phase vocoder, we will run all tests again with Rubber Band as a second stretching method.

## Running it

Put the audio in `ExtendedBallroomData/<style>/<id>.mp3` with `extendedballroom_v1.1.xml`, then run from the repository root:

```bash
zsh extended_ballroom/run_all.sh
```
