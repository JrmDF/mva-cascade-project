// ---- theme
#import "@preview/aatts:0.2.0": constants, article, scales

// ---- partials
#import "partials/plugins.typ": tree
#import "partials/content.typ": imrad, imrad-table, alpha-table, references
#import "partials/architecture.typ": block-diagram, teal
#import "@preview/subpar:0.2.2"

#show: article.theme.style.with(header: [Deep Learning project 2026-2027 · Jérémy Saura-Del Fabbro])
#set document(
  title: "Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation",
  author: "Jérémy Saura-Del Fabbro",
  date: auto,
)

// ---- set references
#show ref: set text(lang: "en")
#set ref(supplement: it => {
  if it.func() == figure and it.kind == image {
    "Fig."
  } else {
    it.supplement
  }
})

#set math.equation(numbering: "(1)", supplement: "Eq.")

// ============================================================
// Header
// ============================================================

#let hero = (
  title: [
    Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation
  ],
  subtitle: [
    What does a neural decoder generalise to?
  ],
  meta-top: context text(size: scales().font.sm, fill: constants.palette.grey.medium)[
    Master MVA, ENS Paris-Saclay | Deep Learning project 2026-2027
  ],
  authors: [
    #text(weight: "semibold")[Jérémy Saura-Del Fabbro] \
    #context text(size: scales().font.sm, fill: constants.palette.grey.medium)[
      jeremy.saura\@ens-paris-saclay.fr · Code: #link("https://github.com/JrmDF/mva-cascade-project")[github.com/JrmDF/mva-cascade-project]
    ]
  ],
  abstract: [
    Quantum computers need error correction, and therefore a decoder that infers from noisy parity checks which errors occurred. _Cascade_, a recent convolutional neural decoder, is trained at a single noise level and reported to outperform the standard BP+OSD decoder. We ask what such a decoder generalises to. We train twelve small models on the $[[72, 12, 6]]$ bivariate bicycle code, at six noise levels, and test each of them at all six. At 0.1% noise, the models trained at 0.1% make about 9 times more errors than those trained at 0.4% and above. Without retraining, a model also handles experiments twice as long with almost no loss, but it fails on the larger $[[144, 12, 12]]$ code. Finally, changing the settings of BP+OSD divides its error rate by up to 38, which makes it about as accurate as _Cascade_ and better than all our models on the small code.
  ],
)


// ============================================================
// Sections
// ============================================================

#let introduction(work) = [
  
  Quantum computers promise to outperform classical ones on certain problems, such as finding the prime factors of a large integer. However, they suffer from physical noise, which prevents algorithms from running properly. Quantum error correction (QEC) is therefore necessary to perform logical operations at low error rates.

  A QEC code, denoted $[[n, k, d]]$, encodes $k$ logical qubits into $n$ physical ones, protecting against errors up to weight $floor((d-1)/2)$, where $d$ is the code distance. As we cannot read the qubits without disturbing them, we retrieve error information by repeatedly measuring parity checks on small groups of qubits. If an error occurs on a data qubit, it can flip the parity of the checks it belongs to. The checks that change between two rounds then form the syndrome, which the decoder reads to predict whether each logical qubit was flipped.

  In practice, a decoder needs to be both accurate and fast enough to correct errors in real time. Belief propagation (BP) is fast but often fails to converge on quantum codes @poulin2008iterativedecodingsparsequantum. Adding ordered statistics decoding (BP+OSD) @PhysRevResearch.2.043423 improves its accuracy, but at a significant computational cost.

  That is why #cite(<gu2026scalableneuraldecoderspractical>, form:"prose", style: "apa")~@gu2026scalableneuraldecoderspractical propose to use a neural decoder to simultaneously overcome these two limits. They introduce _Cascade_, a convolutional neural network decoder that exploits the geometric regularity of QEC codes. They train it at a single high noise level and show that it remains accurate on bivariate bicycle (BB) codes @Bravyi_2024 at lower physical error rates, which it was not trained for.

  However, they report only one training noise level for BB codes, and never test the decoder above it. We do not know how much this choice matters, or how the decoder behaves in other conditions. Hence our question: _what does a neural decoder generalise to?_
  
  To answer it, we train small models based on the authors' released code at six error rates on the $[[72, 12, 6]]$ code (BB72), and compare them with BP+OSD. Even when tested at 0.1% noise, the models trained at 0.1% make 8 to 10 times more errors than those trained at 0.55%. We also test our decoder, without retraining, in two new settings. Its error per round barely changes when the experiment lasts twice as long, but its predictions are poor on the larger $[[144, 12, 12]]$ code (BB144).

]

#let decoding(work, float: true) = [

  BB codes @Bravyi_2024 are quantum low-density parity check (LDPC) codes @PRXQuantum.2.040101 featuring a combination of high encoding rates and large distances. They are built on a $ZZ_l times ZZ_m$ torus, where each site holds two data qubits, one $X$ check and one $Z$ check. The checks correspond to the stabilizers of the code whose connectivities are defined by polynomials over the torus. As the checks of the BB codes have the same neighbourhoods up to a translation on the torus, the code exhibits a translation symmetry which enables weight-sharing across the code.

  #figure(
  image("../figures/bb72.png", width: 85%),
  caption: [The BB72 code on a torus. The lines link one X check to its six data qubits: four neighbours and two distant ones. Every X check follows the same pattern, and Z checks a mirrored one.],
  ) <fig-bb72>

  For example, the BB72 code encodes 12 logical qubits in 72 data qubits tiled on a $ZZ_6 times ZZ_6$ torus. It has 72 checks (36 $X$-type and 36 $Z$-type stabilizers), each connected to 6 data qubits (see @fig-bb72).

  To measure the error suppression of a QEC code, we simulate a _memory experiment_, in which logical qubits are stored over time under physical noise. For this purpose, the logical qubits are initialised in a known logical state and go through $R$ rounds of check measurements to obtain the syndrome. At the end, a noiseless measurement of the data qubits reveals the final logical state.
  
  To replicate the noise, we use a circuit-level depolarising noise model: every gate, idle step, reset and check measurement of the circuit fails with probability $p$, called the physical error rate. A failed gate or idle step applies a random Pauli error to its qubits, and a failed reset or measurement flips its result. The weight of the syndrome, i.e. the number of checks that change, grows with $p$: on average, about 16 at 0.1% against 73 at 0.55%.

  The learning problem is then the following (see @fig-decoding). The neural decoder takes as input the syndrome, a $7 times 72$ binary table (6 rounds and the final measurement, 72 checks) where 1 indicates a detection event. It outputs a 12-bit vector indicating for each logical qubit whether it was flipped.  This is therefore a multi-label binary classification, and the true labels come from comparing the final logical state with the initial one.

  #figure(
  image("../figures/schema.png", width: 85%),
  placement: bottom,
  scope: "parent",
  caption: [The decoding problem, drawn on a small surface code with one type of error. Errors (red) flip the checks around them, and the checks that change between two rounds (blue stars) form the syndrome. The decoder only sees the stars, and predicts whether the logical qubit was flipped.],
) <fig-decoding>

  We consider that an experiment fails if at least one of the 12 predictions is wrong, which gives the block error rate $P_"block"$. This probability is converted into an error rate per logical qubit and per round $P_L$, which is the main metric of our experiments.

  $ P_L = 1/2 (1 - (2 (1 - P_"block")^(1\/k) - 1)^(1\/R)) $ <eq-pl>

] 

#let methods(work, float: true) = [
  
  == Model

    #subpar.grid(
    columns: (auto, auto),
    column-gutter: 3em,
    align: bottom,
    figure(block-diagram([One residual block], (
      ([*Conv.* checks #sym.arrow.r qubits], true),
      ([BN], false),
      ([MLP $H -> 2H -> H$], false),
      ([*Conv.* qubits #sym.arrow.r checks], true),
      ([BN], false),
      ([MLP $H -> 2H -> H$], false),
    ), before-sum: $times gamma$, after-sum: [BN], accent: teal, width: 12em), caption: []), <fig-model-a>,
    figure(table(
      columns: 3,
      align: (left, right, right),
      table.header[][Paper][Ours],
      [Channels between blocks, $H$], [#sym.lt.eq 512], [32],
      [Channels inside a block], [$H\/4$], [$2 H$],
      [Number of blocks, $L$], [#sym.lt.eq 14], [6],
      [Parameters (largest model)], [#sym.approx 7 M#super[\*]], [0.38 M],
      [Readout], [mean, MLP], [GRU],
      [Training examples], [266 M], [10 M],
      [Optimiser], [Muon, Lion], [AdamW],
      [Compute], [#sym.lt 100 h, H200], [45 min, T4],
    ), kind: image, caption: []), <fig-model-b>,
  placement: top,
  scope: "parent",
  caption: [(a) One of the $L$ residual blocks of our decoder. BN is batch normalisation, $gamma$ a learned scale and $H$ the number of channels. (b) Differences between the model of the paper and ours. #super[\*]Our estimate for $H = 512$ and $L = 14$, from the size per block given by the authors.],
  label: <fig-model>,
  )


  #cite(<gu2026scalableneuraldecoderspractical>, form: "prose", style: "apa")~@gu2026scalableneuraldecoderspractical design _Cascade_ around three properties. _Locality_: an error only affects the checks close to it, so a stack of local operations can resolve the syndrome step by step. _Translation equivariance_: every site has the same surroundings, so the same rules can be used everywhere on the torus. _Anisotropy_: the direction a message comes from matters, so each direction has its own weights. A convolution has all three. Our model follows the authors' released code @gu2026cascade_repo, which differs slightly from the description in the paper.

  The model first embeds the syndrome into a vector of dimension $H$. These vectors go through $L$ residual blocks, each with one convolution from the checks to the data qubits and one back to the checks (see @fig-model-a). In a convolution, each site sums the messages of its 6 neighbours over 2 consecutive rounds. The weights depend on the direction of the neighbour and on the type of site, but not on its position. After the last block, the information is on the checks, so a final convolution transfers it to the data qubits. We then sum the vectors over the support of each logical qubit, i.e. the data qubits that define it. Finally, a GRU reads the rounds in order and summarises them into a single vector per logical qubit, from which a linear layer predicts whether it was flipped.
  
  All these weights are shared across positions, rounds and logical qubits. The same model can therefore run on more rounds or on a larger BB code without retraining. The values used in this work are reported in @fig-model-b.

  == Training

  The training data is generated on-the-fly using _Stim_~@Gidney_2021, by simulating memory experiments on BB72 with $R=d=6$ rounds. We minimise the binary cross-entropy over the 12 outputs using AdamW @loshchilov2019decoupledweightdecayregularization with a $3 times 10^(-3)$ peak learning rate. The learning rate starts with a linear warmup and then follows a cosine schedule down to 10% of its peak value. We also clip the gradients, and evaluate an exponential moving average (EMA) of the model weights with decay rate $beta = 0.999$.

  Gu et al. report that training directly at high noise can leave the network at chance level for a long time. We therefore use their three-stage curriculum, without testing its effect ourselves. First, the model trains at a low noise level $p_"start" = 0.1%$, where the syndromes are light and easier to decode (1% of the steps). Second, the noise level increases from $p_"start"$ to the target $p_"target"$ over a fixed number of examples (1% again). Third, training continues at $p_"target"$ for the remaining 98% of the steps.

  We train two models for each error rate $p_"target" in {0.1, 0.2, 0.3, 0.4, 0.55, 0.7}%$, with different seeds, which gives twelve models. They all share the same architecture and see the same number of training examples ($10^4$ steps of 1024 examples).

  == Evaluation

  We test each model at the same six error rates, on newly simulated data. We stop the evaluation after 400 failures or after $10^6$ shots, and report 95% Wilson confidence intervals. To evaluate the transfer capability, in time and distance, of the models, we also test one model trained at 0.55% (first seed), without retraining, on BB72 with $R = 12$ rounds and on BB144 with $R = 6$ and $R = 12$ rounds. 

  We compare our models with BP+OSD @PhysRevResearch.2.043423 on the same circuits, with two sets of settings: those of the paper (product-sum, 30 iterations, order 60) @gu2026scalableneuraldecoderspractical and ours (min-sum, 100 iterations, order 10). For the former, we stop after 200 failures.

]

#let results(work, figure-width: 70%, float: true) = [
  
  == A stronger baseline

  #figure(
  image("../figures/baseline.png", width: 85%),
  caption: [Logical error rate on BB72 with 6 rounds. The bars are 95% confidence intervals. The points of _Cascade_ are read off from Fig. 2a of @gu2026scalableneuraldecoderspractical.],
  ) <fig-baseline>

  The performance of BP+OSD depends strongly on its settings. As @fig-baseline shows, our settings (black curve) produce 38 times fewer errors than the paper's settings (red curve) at 0.1%, and 3.6 times fewer at 0.7%. They are also about as accurate as _Cascade_ (blue diamonds). On BB72, the accuracy gain that the authors report over BP+OSD therefore comes mostly from the settings of the baseline. We changed the algorithm, the number of iterations and the order at the same time, so we cannot say which one matters most. We did not run BP+OSD on BB144, where the authors report their largest gain, nor compare the speed of the decoders, which is the other argument for _Cascade_.

  Our model trained at 0.55% (green curve) far outperforms BP+OSD with the settings of the paper. It makes 1.7 to 2.8 times more errors than _Cascade_ between 0.1% and 0.4%, although it saw 26 times fewer training examples.

  == Training on noisier data <sec-noise>

  #subpar.grid(
  columns: (auto, auto),
  column-gutter: 4em,
  align: bottom,
  figure(image("../figures/training_noise.png", height: 5.4cm), caption: []), <fig-noise-a>,
  figure(image("../figures/heatmap.png", height: 5.4cm), caption: []), <fig-noise-b>,
  placement: bottom,
  scope: "parent",
  caption: [Effect of the noise level during training, on BB72 with 6 rounds. (a) Models tested at 0.1% noise, with 95% confidence intervals. (b) $P_L$ divided by the $P_L$ of BP+OSD with our settings, averaged over the two seeds (geometric mean). Red frames mark equal training and test noise.],
  label: <fig-noise>,
  )

  One could expect a model to perform best at the noise level it was trained for. @fig-noise-a shows the opposite at low noise: when tested at 0.1% error rate, the models trained at 0.1% make around 9 times more errors than those trained at 0.4% and above. The gain levels off at around 0.4%, and beyond that the differences are small. @fig-noise-b shows the same trend at every test level. It also answers the question left open by the paper: the decoder still works above its training noise, since the model trained at 0.55% stays at 2 times the error rate of BP+OSD when tested at 0.7%. However, none of our models beats BP+OSD with our settings. The best one makes 1.8 times more errors.

  A possible explanation is that low noise provides few useful examples. At 0.1%, a syndrome contains about 16 detection events, and most of them are easy to decode, so the loss may quickly become small and teach the model little. At 0.55%, it contains about 73, and the heavy syndromes are the difficult ones: at this noise level, BP+OSD fails on 17% of the heaviest quarter of the syndromes, against 2% of the lightest. As the convolutions are local, what the model learns on these dense syndromes may still apply to sparse ones, while the reverse is less likely. We did not test this explanation. All models have the same training budget, so longer training at low noise might also reduce the gap.

  == Longer yes, larger no

  In @fig-transfer, we observe that doubling the number of rounds on BB72 barely changes the logical error rate $P_L$ of our neural decoder. This is consistent with its design: the convolutions and the GRU apply the same weights at every round, and a longer experiment repeats the same local patterns in time.
  
  Nevertheless, the same model fails on the larger BB144 code, whatever the number of rounds. At 0.1% test error rate, its logical error rate reaches $8 times 10^(-3)$, only 4 times lower than without any decoding. The local connectivity is the same for both codes, so the convolutions see familiar patterns. The step that changes most is the readout. Before the GRU, we sum the vectors over the support of each logical qubit, which contains 6 data qubits on BB72 and 12 on BB144, with different shapes. The GRU and the last layer have only seen sums over 6 qubits, and may not know how to read a sum over 12. A second possible reason is that, with a distance twice as large, the decoder must combine information over a larger region, which BB72 never required. We did not test these explanations. Training directly on BB144 would show whether a model of this size can decode it.

  #figure(
  image("../figures/transfer.png", width: 100%),
  caption: [Transfer of one model, trained on BB72 with 6 rounds at 0.55% noise, to longer experiments and to the larger code BB144, without retraining. The dotted line is the error rate without any decoding. Points where more than 99% of the experiments fail are left out.],
  ) <fig-transfer>

]

#let conclusion(work) = [

  What does a neural decoder generalise to? On BB72, our small models generalise to other noise levels, provided that they are trained at 0.4% or above. The model trained at 0.55% makes 2 to 2.8 times more errors than BP+OSD at every test level, including 0.7%, which is above its training noise (@sec-noise). It also handles twice as many rounds with almost no loss. However, it does not generalise to the larger BB144 code, where its error rate is only 4 times lower than without any decoding. Our comparison also shows that the baseline must be chosen with care: on BB72, changing the settings of BP+OSD alone divides its error rate by up to 38.

  These results have limits. Our models are much smaller than those of #cite(<gu2026scalableneuraldecoderspractical>, form:"prose", style: "apa")~@gu2026scalableneuraldecoderspractical and saw 26 times fewer examples, so larger ones may behave differently. We also trained on a single code and tested the transfer with a single model. The next step would be to train on BB144, or on both codes at once. Retraining only the readout on BB144, with the convolutions frozen, would also show which part of the model fails to transfer.
  
]


// ============================================================
// Body
// ============================================================

#let first-page = [
  = Introduction

  #introduction("paper")
]

#let body = [
  #first-page

  = Decoding as a learning task

  #decoding("paper")

  = Methods

  #methods("paper")

  = Results and discussion

  #results("paper")

  = Conclusion

  #conclusion("paper")

  #references(title: [References])
]

#show: article.layouts.base.with(..hero)

#body
