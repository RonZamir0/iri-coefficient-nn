# Prior art and positioning

## Closest work: Ji et al. (2026)

An MLP with 7 inputs (day of year, UT, latitude, longitude, altitude, Kp, and
**IRI electron density**), one hidden layer of 200 nodes, ReLU, dropout 0.1, L1
loss, Adam. That is exactly E1 variant B, the input-feature form.

Trained on COSMIC-1 radio occultation data 2007-2019, binned 5 deg by 15 deg by
15 km by 1 hour, over 200-700 km altitude.

Results: correlation 0.77 to 0.86, RMSE 0.26 to 0.21 (about 19% improvement),
p < 0.001, with gains across all Kp bands.

**What it validates.** The premise works: an MLP given IRI output plus a
geomagnetic index beats IRI by a solid margin. It also establishes the
presentation format of reporting gains stratified by Kp band.

**What it leaves untouched.** They trained on satellite data covering the whole
globe. Nobody has asked what happens when the training data is a sparse,
clustered ground network. That gap is this project.

One-sentence positioning: *Ji et al. showed this works when training data covers
the globe; nobody has shown what happens with a sparse ground network.*

**Two cautions from it.**

Their climatology baseline, a constant global bias, scored *worse than IRI
itself* (0.29 versus 0.26). A reminder to build the baseline ladder properly
rather than beating a strawman.

Their independent incoherent-scatter-radar validation was **mixed**, with IRI
winning at several local times. Expect the same shape against independent TEC,
and decide in advance how to report it rather than discovering it at the end.

**Methodological note.** Their split description is ambiguous: the abstract says
validation used 2014 and 2019, while the body says "2014 to 2019 for validation,
and 2015 to 2018 for testing." Table 2 and the prose also disagree on the
baseline RMSE (0.29 versus 0.30). Worth being more precise than they were.

## IRTAM

The assimilative system this project benchmarks against. Same data, same
representation family.

IRTAM reports that its corrections do not propagate far from assimilated
stations. That is the main risk to this project's premise, and the reason the
gate's decorrelation measurement exists: if PyIRI's error decorrelates as
quickly as IRTAM's corrections decay, a global low-order correction has little
to work with.

Its useful property for us is that GAMBIT publishes which stations it
assimilated at each timestamp, which gives a held-out set defined by the
benchmark rather than chosen by us.

## Also relevant

**GA-based CCIR refitting.** The static version of this idea, already done. Uses
a genetic algorithm to re-fit coefficients to observations. This is why the
project must be driver-conditioned rather than a static refit: static refitting
is convex least squares and a network adds nothing.

**Liu et al., LSTM forecasting of spherical-harmonic coefficients.** Same
technique of learning in coefficient space, applied to forecasting rather than
correction. Technique precedent, different target.

**Meyer and Pebesma, Area of Applicability.** The formal version of the transfer
radius, with a dissimilarity index and spatial block cross-validation. Cite it;
do not reinvent it.

**Hydrology, prediction in ungauged basins with LSTMs.** Models trained on
gauged catchments transfer to 93-97% of ungauged ones. An encouraging precedent
for the spatial-transfer question from a field with the same structure: sparse
point measurements, a need to predict in between.

**Machine learning inside data assimilation.** ADAF, FuXi-DA, 4DVarFormer. The
context for the "better background field" framing, where a learned model feeds
assimilation rather than competing with it.

## Still to read

The 2026 open-access review *Modeling and prediction of the ionosphere with deep
learning*, at `https://www.oaepublish.com/articles/ir.2026.04`, for remaining
scoop risk.

Note that Wiley full text for Ji et al. and Yang and Fang was not retrievable
(403 on every route), so those assessments rest on abstracts, figures and quoted
passages in secondary sources, except where the PDF was supplied directly.

## One correction worth recording

Yang and Fang was initially read as a residual-learning paper. It is not. The
evidence is explicit in the text: "the inputs of IRI results accelerate the
convergence," meaning IRI output is used as an **input feature**, not as an
additive prior. This distinction is the whole substance of E1 variants B versus
C, so it matters.
