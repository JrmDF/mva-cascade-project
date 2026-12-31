// diagrams of the neural decoder: the whole model, and one residual block

#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#let teal = rgb("#0B8F7F")
#let grey = rgb("#8A93A0")
#let light = rgb("#F3F5F7")
#let edge-stroke = 0.6pt + grey

// ---- the whole model: (name, what it does, shape of its output)
#let pipeline(..steps) = {
  set par(justify: false, leading: 0.4em)
  let steps = steps.pos()
  grid(
    columns: steps.map(s => (auto, 1fr)).flatten().slice(0, -1),
    align: center + horizon,
    row-gutter: 0.45em,
    ..steps.map(s => (
      box(fill: if s.at(2, default: false) { teal.lighten(85%) } else { light },
        stroke: 0.6pt + if s.at(2, default: false) { teal } else { grey },
        radius: 0.3em, inset: (x: 0.3em), height: 2.8em, align(center + horizon, text(size: 0.76em, s.at(0)))),
      text(fill: grey, size: 1.1em, sym.arrow.r),
    )).flatten().slice(0, -1),
    ..steps.map(s => (text(size: 0.72em, fill: luma(90), s.at(1)), [])).flatten().slice(0, -1),
  )
}

// ---- a residual block, from top to bottom: each layer is (body, is-convolution)
#let block-diagram(title, layers, skip: none, before-sum: none, after-sum: none, accent: grey, width: 9.6em) = {
  set par(justify: false, leading: 0.35em)
  set text(size: 0.8em)
  let n = layers.len()
  let w = width
  align(center, stack(dir: ttb, spacing: 0.7em,
    text(size: 1.1em, weight: "bold", fill: accent, title),
    context diagram(
      spacing: (2em.to-absolute(), 0.9em.to-absolute()),
      node-corner-radius: 2pt,
      edge-stroke: edge-stroke,
      node-inset: 2.5pt,
      node((0, 0), circle(radius: 0.22em, fill: grey), inset: 0pt, name: <in>),
      ..layers.enumerate().map(((i, l)) => node((0, i + 1), l.at(0), width: w.to-absolute(), height: 1.55em.to-absolute(),
        fill: if l.at(1) { teal.lighten(80%) } else { light }, stroke: 0.6pt + if l.at(1) { teal } else { grey })),
      node((0, n + 1), $+$, shape: circle, stroke: 0.7pt + grey, inset: 2pt),
      ..range(n).map(i => edge((0, i), (0, i + 1), "-|>")),
      edge((0, n), (0, n + 1), "-|>", label: before-sum, label-side: right, label-pos: 60%, label-sep: 4pt),
      edge((0, 0), (0.8, 0), (0.8, n + 1), (0, n + 1), "-|>", corner-radius: 2.5pt, label: skip, label-side: left, label-pos: (2, 45%), label-sep: 3pt),
      ..if after-sum != none {(
        node((0, n + 2), after-sum, width: w.to-absolute(), height: 1.55em.to-absolute(), fill: light, stroke: 0.6pt + grey),
        edge((0, n + 1), (0, n + 2), "-|>"),
      )},
    ),
  ))
}