// ---- theme
#import "@preview/aatts:0.2.0": constants, poster

// ---- partials
#import "partials/helpers.typ": gap, meta
#import "partials/plugins.typ": qr
#import "partials/content.typ": byline, imrad-table, references
#import "partials/displays.typ": quoted
#import "partials/diagrams.typ": flow, arch-diagram

#show: poster.theme.style
#set text(size: 0.8em)
#set document(
  title: "Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation",
  author: "Jérémy Saura-Del Fabbro",
  date: auto,
)

// ============================================================
// Header
// ============================================================

#let hero = (
  title: block(width: 100%)[
    #v(-0.7em)
    #align(center)[
      Scalable Neural Decoders for Practical Fault-Tolerant Quantum Computation
    ]
    #v(-0.5em)
    #line(length: 100%, stroke: 9pt + rgb("#36dac4"))
    #v(-1em)
  ],
  meta-top: [
    #grid(
      columns: (1fr, 2fr, 1fr),
      align: (left + horizon, center + horizon, right + horizon),
      // Logo gauche (MVA)
      image("assets/logo_mva.png", width: 100%),
      
      // Centre : Nom, email, et affiliation/projet
      stack(
        dir: ttb,
        spacing: 0.8em, // <-- augmentez si besoin (ex: 1em)
        align(center)[#text(weight: "bold", size: 1.3em)[Jérémy Saura-Del Fabbro]],
        align(center)[#text(fill: luma(100), size: 0.9em)[jeremy.saura\@ens-paris-saclay.fr]],
        align(center)[#meta[Master MVA — ENS Paris-Saclay | Deep Learning project · 2026]],
      ),
      
      // Logo droite (ENS Paris-Saclay) - pensez à adapter le nom du fichier
      image("assets/logo_ens.png", width: 100%),
    )
  ],
)

#let cmt(body) = text(fill: luma(110), style: "italic")[\/\* #body \*\/]

#let alg(title, lines, size: 1em, accent: black) = block(
  width: 100%,
  breakable: false,
  stroke: (y: 1.8pt + accent),
  inset: (y: 0.5em),
)[
  #set par(justify: false, leading: 0.45em)
  #set text(size: size, hyphenate: false)
  #stack(
    dir: ttb,
    spacing: 0.45em,
    [*#title*],
    line(length: 100%, stroke: 0.9pt + accent),
    grid(
      columns: (1.6em, 1fr),
      column-gutter: 0.6em,
      row-gutter: 0.5em,
      align: (right + top, left + top),
      ..lines.enumerate().map(((i, l)) => (
        text(fill: luma(120))[#(i + 1)],
        pad(left: l.at(0) * 1.3em, l.at(1)),
      )).flatten(),
    ),
  )
]

// ============================================================
// Body
// ============================================================

#let body = [

  == Introduction

  #v(-1em)
  == Model

  #v(-1em)
  == Training and initialisation

  #v(-1em)
  == Data and choice of Q

  #colbreak()
  
  == Effect of the initialisation

  #v(-1.5em)
  == Recovered partition

  #v(-1.5em)
  == Conclusion

  #v(-1.5em)
  #show bibliography: set text(size: 0.8em)
  #references(title: [References])
]

// `body` is a variable, main.typ reuses it (w/ `hero`) for the preview
#show: poster.layouts.base.with(..hero, columns: 2)

#body