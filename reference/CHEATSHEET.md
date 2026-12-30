cheatsheet — Compact canonical Partdown 2/3 syntax cheatsheet (~95% of everyday modeling)

Syntax:
  // 1. DOCUMENT HEADER, PARAMETERS & METADATA
  partdown 2                          // or `partdown 3` (adds unit-inferred params, `inch`, inline skin/cut(skin:), tube(spline))
  part "PartName" {
    param w: length = 60 in 20..200   // Partdown 2: typed param with optional `in min..max`
    // Partdown 3 also accepts: param w = 60 mm in 20..200 mm (units: mm, cm, m, inch, deg, rad, g, kg)
    let half = w / 2                  // local binding (math: +, -, *, /, sin, cos, sqrt, abs, min, max)
    material "6061-T6" (density: 2.7 g/cm3, modulus: 69 GPa, yield: 276 MPa)
    made by machine                   // or: made by laser_cut then bend then weld or made by stamp then coat
    check size.x <= 120 mm            // inline design assertions verified by check/audit/MCP
    check min_wall >= 1.5 mm
  }
  
  // 2. FRAMES & SKETCH PLANES
  frame f = place(origin: [0, 0, 10], z: [0, 0, 1], x: [1, 0, 0])
  frame g = place(body.top, at: [10, 0])
  sketch s on xy { ... }              // planes: xy, xz, yz, xy(15), body.top, f, place(...)
  
  // 3. 2D SKETCH PRIMITIVES, PATHS & TRANSFORMS
  rect(w, h[, corner: r])             circle(d: 20)  |  circle(r: 10)
  ellipse(w, h)                       ngon(6, across: 16)
  slot(from: [-6, 0], to: [6, 0], width: 6)
  polygon([[0,0], [20,0], [10,15]])   stroke([[0,0], [20,0], [20,10]], width: 3)
  text("A1", height: 8, font: sans, at: [0, 0], align: center)
  import("logo.svg", width: 20, at: [0, 0], turn: 0 deg)
  path([x0, y0],
    line([x1, y1]),
    arc([x2, y2], through: [mx, my]),             // 3-point arc (use `through:`, NOT `via:`)
    arc([x3, y3], radius: 6, way: ccw),           // radius arc (requires `way: cw|ccw`)
    arc([x4, y4], center: [cx, cy], way: cw),     // center arc (equal start/end radius)
    spline([[x5, y5], [x6, y6]])
  )
  move(p, by: [dx, dy])   turn(p, 45 deg)   mirror(p, across: x|y)
  repeat(p, at: row(from: [0,0], to: [30,0], count: 4))
  repeat(p, at: grid(center: [0,0], count: [3,2], step: [12,10]))
  repeat(p, at: ring(center: [0,0], d: 40, count: 6, start: 0 deg))
  repeat(p, at: spread(boundary, step: 8, margin: 2, stagger: true))
  out = (a + b) - c & d               // + union, - difference, & intersection (NOT *)
  
  // 4. 3D SOLID FEATURES & CUTS
  body  = extrude(s, 12[, from: 2][, down: true | both: true][, draft: 5 deg])
  pock  = cut(s[, depth: 5][, from: 0][, down: true | both: true][, draft: 3 deg][, outside: true])
  hub   = revolve(s, axis: x|y|[dx,dy][, at: 0][, angle: 360 deg])
  taper = loft([s0, s1, s2])          // 2 coaxial circles = exact cone/cyl; 3+ = smooth C2 NURBS
  rail  = sweep(s, along: [[0,0,0], [0,0,20], [20,0,20]], bend: 6)
  curve = sweep(s, along: spline([[0,0,0], [0,5,15], [10,0,30]]))
  pipe  = tube(along: [[0,0,0], [0,0,25], [20,0,25]], d: 8, bend: 6, wall: 1.5)
  coil  = tube(along: helix(d: 20, pitch: 5, turns: 4), d: 2)
  bolts = hole(body.top, at: ring(center: [0,0], d: 36, count: 6), d: 4.5,
               depth: 10, counterbore_d: 8, counterbore_depth: 4)
  cup   = shell(open: body.top, wall: 2)          // omit `open:` for closed internal cavity
  panel = skin(grid_3d, thick: 2 mm)              // Partdown 3 also accepts `, side: inside`
  stock = import("blank.step"[, scale: 1][, origin: ...])
  sub   = cut(import: "tool.part"[, outside: true])
  
  // 5. FINISHES, DRAFT & 3D PATTERNS
  f1 = fillet(edges(body.top), 1.5)
  f2 = fillet(edges(near: [10, 0, 12]), [1, 2], at: [[10, -5, 12], [10, 5, 12]])
  f3 = fillet(between: [f_left, f_right], full: f_top)
  c1 = chamfer(edges(body.bottom), 1)             // or [d1, d2], along: face | d, angle: A, along: face
  d1 = draft(body.near([20, 0, 6]), angle: 3 deg, from: f)
  p1 = repeat(fin, count: 4, by: [10, 0, 0])
  p2 = spin(fin, count: 6, about: z[, step: 60 deg])
  p3 = mirror(lug, across: yz)
  
  // 6. FACE & EDGE SELECTORS
  Faces: feat.top | .bottom | .start | .end | .right | .left | .front | .back | .sides | .walls | .floor
         feat.near([x, y, z])   (point strictly inside one face)    feat.side(profile.top | profile.edge[0])
  Edges: edges(feat.top) | edges(feat) | edges(feat, vertical|horizontal|circular) | edges(a, b, convex|concave)
         edges(near: [x, y, z])   |   combine with `+`: edges(a.top) + edges(b.top)
  
  // 7. ASSEMBLIES
  assembly "Unit" {
    use base = part("base.part", w: 60)
    use lid  = part("lid.part", mirror: yz)       // add `copies: N` with a frame set (e.g. `base.mounts`)
    joint j1 = fixed(base.mount, lid.foot, same_way: true)
  }
  
  // 8. COMMON GOTCHAS
  - 3-point arc uses `through:` (not `via:`); `radius:` / `center:` require `way: cw|ccw`.
  - 2D intersection is `&` (not `*`); comments are `//` (not `#`).
  - Omit `depth:` on `cut(...)` and `hole(...)` for through features.
  - `.near([x,y,z])` must avoid edges/vertices; query `inspect --edges --near X,Y,Z --radius R`.
  - Batch multiple cards: `partup docs fillet edges shell` or MCP `docs(topics: ["fillet", "edges"])`.

Example:
  partdown 2
  part "Bracket" {
    param w: length = 50 in 30..100
    material "6061-T6" (density: 2.7 g/cm3)
    sketch base on xy {
      outer = rect(w, 30)
      slot_cut = slot(from: [-6, 0], to: [6, 0], width: 6)
      prof = outer - slot_cut
    }
    body = extrude(base, 10)
    bolts = hole(body.top, at: row(from: [-18, 0], to: [18, 0], count: 2), d: 5)
    r1 = fillet(edges(body.top), 1.5)
    check size.x <= 100 mm
    check min_wall >= 2 mm
  }

Notes:
  Use `partup docs <TOPIC>` or MCP `docs(topics: [...])` for detailed examples of any individual feature.
