Note: I am not a scientific writer (yet). This is merely an attempt to have a written record of this project/experiment in the form of an academic paper.

## Abstract

## Introduction

EEG signal processing is central to decoding and interpreting the human brain for developing BCIs (brain-computer interfaces), identifying seizures, differentiating brain states, and guiding neuromodulation applications, among other use cases. Using non-invasive external electrodes, EEG can be collected continuously with ever-increasing comfort for the bearer. The resulting time series data in its raw form various in direct usefulness, conflating target signals, environmental noise, bodily noise (EMG, EOG), and transmission noise at the hardware level. In most applications, signal processing and feature extraction are used to turn these time series into usable features for prediction models, especially for purposed BCIs.

For EEG decoding, existing methods for electrode selection rely on cross-validation, anatomical knowledge, and statistical filtering. With these methods, model developers are forced to use guesswork and an abstracted view of the underlying neurological phenomena which can be computationally expensive and uninterpretable. While established methods have shown to increase prediction accuracy and decrease model complexity, there has been little work on developing biologically-informed and interpretable methods of electrode selection. The experiment described in this work is intended to explore a novel method of determining and visualizing electrode "importance" for the purpose of feature selection.

## Methods

### Dataset and Feature Preprocessing

Our principle dataset for this experiment was the 2009 Motor Movement/Imagery EEG dataset[^2], using subjects 001, 002, 003, and 004. Or method of processing an input electrophysiological time series and scoring electrode importance is as follows:

- Apply a global notch filter at 60Hz.
- Apply and cache bandpass filters for the Alpha, Beta, Delta, Theta, Gamma, Whole (1-100Hz), and standard (1-30Hz) bands.
- Filter detected EMG and EOG artifacts
- Per-band, take the hilbert transform (A), and uniform filter (B) with a resolution of 2 seconds, and calculate the time series "deviation" (A-B)/B. Deviation here refers to the fact that A-B nets with the phase-invariant signal (A) average or baseline signal (B) removed. The subsequent division by B stabilizes against unexpected noise throughout the signal. This leaves phase-invariant changes caused by frequencies faster than 2Hz within each 2s window.
- For each electrode, using the magnitude of the deviation, we linearly increase that electrode's score. Repeat for every time point.
- The above process is used on each individual subject. Additionally, we coalesce them into a single, "cross-subject" set of scores.
- To derive floating point weights for each electrode, we softmax each score by the 99.9th percentile.

This process is channel-agnostic, meaning it functions identically on CSD and Inverse-solved EEG time series' as well. We did not distinctly validate the sufficiency of the method on CSD-transformed EEG channels.

### Model Training

For evaluation, we use a 2-layer CNN with batch normalization as a classifier on the target dataset. The input EEG features (channels) are multiplied by the given weights. For top-percentile weights, channels with weights below the 25th percentile are zeroed. For multiplicative weights, weights are left as is in softmax form. The scalar product of each channel's time series data and the channels respective weights are then used as the input features for training and evaluation. Finally, for multicolony weights (both top-percentile and multiplicative), we generate several sets of weights based on contiguous blocks of 75ms chunks of EEG, rather than the entire duration of the event. Given that we are classifying motor imagery, we exclusively use the alpha and beta bands, where the total number of input features is 2N for N channels. The weights for the alpha band and beta band are applied to the bands separately before they are fed to the model.

## Results

We trained 40 models in total. 8 models per subject, as well as 8 models for a full cross-subject test. The accuracy and precision rates using a train-test split of 80%/20% are as follows:

| Model | Subject(s) | Accuracy | Precision |
|---|---|---:|---:|
| CNN α+β, w/ L2, no weights | S002 | 80.56% | 81.01% |
| CNN α+β, no L2, no weights | S002 | 75.00% | 75.00% |
| CNN α+β, no L2, no weights | S004 | 61.11% | 54.32% |
| CNN α+β, w/ L2, no weights | S004 | 61.11% | 62.56% |
| CNN α+β, w/ L2, no weights | S003 | 52.78% | 57.97% |
| CNN α+β, no L2, no weights | S001 | 50.00% | 56.75% |
| CNN α+β, no L2, no weights | S003 | 47.22% | 53.82% |
| CNN α+β, w/ L2, no weights | Coalesced (all subjects) | 46.53% | 47.60% |
| CNN α+β, w/ L2, no weights | S001 | 41.67% | 47.44% |
| CNN α+β, no L2, no weights | Coalesced (all subjects) | 37.50% | 51.68% |

> Here are the top 10 models by accuracy. See Appendix A for the full table.

The CNN with L2 regularization receiving unweighted performed the best, while every combination of alteration decreased accuracy in relative. In terms of binary vs multplicative weights, multiplicative weights performed better than outright binary inclusion. Otherwise, the cross-subject run performed at chance level across all architectures.

## Conclusion

While the weighting strategy appears to have intra-model benefits, their suitability for general decoding tasks is not established. Notably, one limitation of this study is that weights were established from the whole 250ms duration of the dataset's motor imagery events. As such, there is great potential for unrelated noise, occipital cortex "bleeding", and general movement in the signal over the duration of the event (ERS and ERD) to skew or diffuse the weights, limiting their usefulness for an agnostic measure of electrode importance.

## References

[1] Alotaiby, T., El-Samie, F.E.A., Alshebeili, S.A. et al. A review of channel selection algorithms for EEG signal processing. EURASIP J. Adv. Signal Process. 2015, 66 (2015). https://doi.org/10.1186/s13634-015-0251-9

[2] Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/C28G6P

[3] Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. IEEE Transactions on Biomedical Engineering 51(6):1034-1043, 2004. http://www.ncbi.nlm.nih.gov/pubmed/15188875

## Appendix A

| Model | Subject(s) | Accuracy | Precision |
|---|---|---:|---:|
| CNN α+β, w/ L2, no weights | S002 | 80.56% | 81.01% |
| CNN α+β, no L2, no weights | S002 | 75.00% | 75.00% |
| CNN α+β, no L2, no weights | S004 | 61.11% | 54.32% |
| CNN α+β, w/ L2, no weights | S004 | 61.11% | 62.56% |
| CNN α+β, w/ L2, no weights | S003 | 52.78% | 57.97% |
| CNN α+β, no L2, no weights | S001 | 50.00% | 56.75% |
| CNN α+β, no L2, no weights | S003 | 47.22% | 53.82% |
| CNN α+β, w/ L2, no weights | Coalesced (all subjects) | 46.53% | 47.60% |
| CNN α+β, w/ L2, no weights | S001 | 41.67% | 47.44% |
| CNN α+β, no L2, no weights | Coalesced (all subjects) | 37.50% | 51.68% |
| CNN α+β, no L2, binary colony weights | S001 | 13.89% | 1.74% |
| CNN α+β, w/ L2, colony weights | S001 | 13.89% | 1.74% |
| CNN α+β, no L2, colony weights | S002 | 13.89% | 1.74% |
| CNN α+β, no L2, binary colony weights | S002 | 13.89% | 1.74% |
| CNN α+β, w/ L2, binary colony weights | S002 | 13.89% | 1.74% |
| CNN α+β, w/ L2, windowed weights (50 ms) | S002 | 13.89% | 1.74% |
| CNN α+β, no L2, colony weights | S003 | 13.89% | 1.74% |
| CNN α+β, no L2, binary colony weights | S003 | 13.89% | 1.74% |
| CNN α+β, no L2, windowed weights (50 ms) | S003 | 13.89% | 1.74% |
| CNN α+β, w/ L2, colony weights | S003 | 13.89% | 1.74% |
| CNN α+β, w/ L2, binary colony weights | S003 | 13.89% | 1.74% |
| CNN α+β, w/ L2, windowed weights (50 ms) | S003 | 13.89% | 1.74% |
| CNN α+β, no L2, binary colony weights | S004 | 13.89% | 1.74% |
| CNN α+β, w/ L2, binary colony weights | S004 | 13.89% | 1.74% |
| CNN α+β, no L2, colony weights | Coalesced (all subjects) | 12.50% | 1.56% |
| CNN α+β, no L2, binary colony weights | Coalesced (all subjects) | 12.50% | 1.56% |
| CNN α+β, no L2, windowed weights (50 ms) | Coalesced (all subjects) | 12.50% | 1.56% |
| CNN α+β, w/ L2, colony weights | Coalesced (all subjects) | 12.50% | 1.56% |
| CNN α+β, w/ L2, binary colony weights | Coalesced (all subjects) | 12.50% | 1.56% |
| CNN α+β, w/ L2, windowed weights (50 ms) | Coalesced (all subjects) | 12.50% | 1.56% |
| CNN α+β, no L2, colony weights | S001 | 11.11% | 1.39% |
| CNN α+β, no L2, windowed weights (50 ms) | S001 | 11.11% | 1.39% |
| CNN α+β, w/ L2, binary colony weights | S001 | 11.11% | 1.39% |
| CNN α+β, w/ L2, windowed weights (50 ms) | S001 | 11.11% | 1.39% |
| CNN α+β, no L2, windowed weights (50 ms) | S002 | 11.11% | 1.39% |
| CNN α+β, w/ L2, colony weights | S002 | 11.11% | 1.39% |
| CNN α+β, no L2, colony weights | S004 | 11.11% | 1.39% |
| CNN α+β, no L2, windowed weights (50 ms) | S004 | 11.11% | 1.39% |
| CNN α+β, w/ L2, colony weights | S004 | 11.11% | 1.39% |
| CNN α+β, w/ L2, windowed weights (50 ms) | S004 | 11.11% | 1.39% |
