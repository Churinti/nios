# P1 Spike Term (foundation models) - v3.2.0

## Contamination
- Contamination depends on which datasets the **candidate foundation model checkpoint** was pre-trained on, not on the NIOS v2 MDM.
- The NIOS v2 MDM was trained on BNCI2014_001; that is already handled by the LOSO protocol and does not by itself bar BNCI for P1.
- A candidate checkpoint pre-trained on BNCI2014_001 cannot be evaluated on BNCI2014_001.
- Use PhysionetMI or Lee2019 as the evaluation dataset, or a second dataset, unless the candidate checkpoint's pre-training list excludes BNCI2014_001.

## Baseline
- ONNX number: 0.7041.
- scikit-learn number: 0.6840.
- Re-evaluate MDM on the same harness and folds as the new model before claiming improvement.

## Statistical power
- +3 pp with 9 subjects can be noise.
- Require paired 95% CI above zero.
- Confirm on a second dataset.

## Channels
- Candidate checkpoint input must accept 7 channels at 250 Hz (confirmed for the candidate: ONNX input shape [1, 7, None]).
- The 7 sensorimotor channels used in P9 are the reference set; no adaptation needed if the candidate accepts them.
- NIOS v2 MDM uses 7 channels at 250 Hz, but that is a property of v2, not a requirement on the candidate.