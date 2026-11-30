Was watching 2Swap's various YouTube videos on pendulum fractals and chaos. I thought about making a similar set of images/fractals but for gravitational systems. Back in the day I would've done this by hand, but I guess human coders are obsolete; Grok whipped this up like nothing. It did take a good deal of iteration, though; I think this was a fun exercise in striking a balance between letting my brain do the ideating work while leaving the implementation up to AI. 

Choosing the coloring metrics and initial conditions was pretty fun. I felt like I was painting with a broad brush; I could imagine picking out what quantities I wanted to see on the axes and how I wanted to color the fractals and describe that concisely. The implementation would arrive more or less complete within minutes. One nice breakthrough was asking for metrics based not just around the origin, but the center of mass of the system; this led to some fun colorings. Continuing to iterate and fiddle with the bounds of the generated images felt akin to diving into the Mandelbrot set; the level of complexity that you can find is genuinely astounding. (try the turbo colormap!)

The N-body simulation functionality (which wasn't as exciting as I wanted it to be) was an exercise in understanding Shannon entropy; I wanted to measure which systems were highest-entropy (or most "interesting"), but it wasn't immediately obvious that I needed to measure the entropy of the mass histogram (counting the number of objects within various mass ranges and treating that as a probability distribution), rather than just treating each mass as an element of a distribution, with higher-mass objects being treated as "more likely". My goal with this was to simulate a large set of complex systems while being able to easily find the ones that looked cool -- i.e. a large body in the center with several satellites, or a set of bodies with varying masses. These would be notably entropically different than systems with several bodies of similar mass or a few high-mass bodies; when viewed as a mass histogram, the former distributions are spiky and non-uniform whereas the latter are relatively flat and boring.

(If you decide to read the code, or if you know the formula for Shannon entropy off the top of your head, you might recognize that in this case, "interesting" systems with non-uniform mass histograms will actually have *lower* entropy, because of the negative sign out front. This is a bit counterintuitive since these systems will take time to evolve into these lower-entropy states, which contradicts the second law of thermodynamics; though I suspect that this is a local (or short-timescale) effect rather than a global one. Given enough time, and accounting for relativistic effects, energy would be radiated away via gravitational waves, raising the entropy.)

I'll add more thoughts here as they come up. Check out the fun_ones directory for some images I liked.

The rest of this README is AI-generated. (wow, what a sentence!)

# Gravity Fractal

A live map of gravitational universes. The [2-body plane](twobody.html) and the [3-body plane](index.html) vary two initial values of a planar pair or triple. The [N-body cloud](nbody.html) varies two numbers that build a three-dimensional cloud.

Every pixel is its own Newtonian 3-body problem. All of them start as three equal masses. Two of the initial values are the axes of the image — a position, a speed, a heading, G, or the softening — and the other twelve are one number for every system. The whole ensemble is integrated in lockstep; the picture is the snapshot of every system at the current time.

## Initial data

Bodies 1, 2, and 3 default to (−1, 0), (0, 0), and (1, 0), with equal mass `m`. Each x and each y can be a fixed number or one axis. Body 1 is the left mass in that default, body 2 the middle, body 3 the right.

```
v_k = |v_k| (cos α_k, sin α_k)
```

Each coordinate, each speed `|v_k|`, each heading `α_k`, `G`, and the Plummer softening `ε` can be a fixed number or one axis of the plane. The page always has one horizontal quantity and one vertical quantity. The default pair is body 2’s heading across and body 3’s heading up, both over a full turn, with body 1 at rest and bodies 2 and 3 at speed 0.7.

## Color

The default color is the distance of that system's **center of mass** from the origin.

Isolated gravity is an internal force, so the barycenter does not accelerate. It coasts with the initial net momentum. `G` and `ε` do not appear:

```
|v_cm| = |v₁ + v₂ + v₃| / 3
|R_cm|(t) = |v_cm| t
```

In the default family that reduces to `(2V / 3) |cos((θ₂ − θ₃) / 2)|`, which is why the CM picture is a family of diagonals. A fractal in the internal motion shows up in the other colors.

Switch the **Color by** control to see the chaotic structure:

- **RMS distance from origin** — CM drift plus how far the bodies have flown
- **Farthest body from origin** — escape distance
- **Spread about CM** — size of the system in its rest frame
- **Escape basin (from origin)** — which body is farthest from the origin. The left, middle, and right bodies take three samples of the selected colormap, drawn darker when that body is nearer
- **Escape basin (from CM)** — which body is farthest from that system's center of mass, colored the same way
- **Body 1 / 2 / 3 polar θ** — direction of that mass from the origin, `atan2(y, x)`, painted from −180° to 180°. Body 1 is the left mass, body 2 the middle, body 3 the right. These are position angles. They share a name with the velocity angles on the axes and are a different quantity. A body on the origin has no angle and is left dark.
- **Body 1 / 2 / 3 polar θ about CM** — the same direction measured from that system's center of mass, `atan2(y − y_cm, x − x_cm)`, painted from −180° to 180°. A body on the center of mass has no angle and is left dark.

## 2-body plane

[twobody.html](twobody.html) is the same plane with two equal masses. The default places are (−1, 0) and (1, 0), and both speeds are 0.7, so the center-of-mass picture is still a family of diagonals: `|R_cm|(t) = V |cos((α₁ − α₂) / 2)| t`. The default axes are body 1’s heading across and body 2’s heading up. Body 1 is the left mass and body 2 the right. There is no middle body and no third polar angle. `?adaptive=1` turns dynamic timestep computation on, the same as the 3-body page. **Period** colors by the time for the separation to repeat under the same softened force; an unbound pair, or a pair with G ≤ 0, stays dark, and the scale is logarithmic.

## N-body cloud

[nbody.html](nbody.html) places N masses in a ball and integrates them in 3D. The seed is one integer for the whole image. Each system restarts from that seed, so two pixels with the same parameters are the same cloud, and an axis changes only that number. Any two of the other seven numbers are the axes: body count, mass mean, mass standard deviation, cloud radius, speed mean, speed standard deviation, and spin about z. A negative mass or speed is drawn again.

A body of mass m has radius (3m / 4πρ)<sup>1/3</sup> with the fixed density ρ = 40, so a unit mass is about 0.18 across. Bodies whose surfaces touch merge. The survivor is the lowest index in the group, sits at the group's center of mass, and keeps the group's mass and momentum.

Color uses the same colormaps as the 3-body page:

- **Spread from center of mass** — mass-weighted RMS distance from the barycenter, on a log scale
- **Entropy of the mass distribution** — Shannon entropy of a histogram of the body masses. Bin k is [k, k+1), and each body with positive mass is one sample. H = −Σ (cₖ/n) ln(cₖ/n) over occupied bins. Masses in one integer interval score 0. An even split across B bins scores ln B. The scale is linear.

On a machine with float render targets the grid runs on the GPU. Body state is one texture, n wide and n times the body-slot count tall, so the side stops at the GPU texture edge: 16 slots reach 1,024 on a 16,384 edge, and 64 slots reach 256. The body count stops at 2,048, and that many slots reach a side of 8. The Bodies slider starts at 4–48; a higher maximum is accepted up to 2,048 and then clamped. The default cloud stays 16 bodies and the default side stays 128. A larger count costs more. The force grows with the square of the count, and each merge pass with the cube, because every body fragment repeats the pair loop. The dynamic step can repeat that work. Without float render targets the worker pool caps the side at 64 and still uses the same body cap. `?x=mass_mu&y=spin` restores a pair. Dynamic timestep computation is on by default: the time-step slider stays the longest step, and the step shortens while a pair is close. `?adaptive=0` turns it off.

## Run

Any static file server works. From this directory:

```bash
python3 -m http.server 8765
```

Then open [http://localhost:8765](http://localhost:8765) for the 3-body plane, [http://localhost:8765/twobody.html](http://localhost:8765/twobody.html) for the 2-body plane, or [http://localhost:8765/nbody.html](http://localhost:8765/nbody.html) for the N-body cloud.

Physics checks (no browser):

```bash
npm test
```

## Controls

| input | action |
| --- | --- |
| click the plane | inspect that system's orbit |
| space | run / pause |
| R | reset the ensemble |
| Resolution | grid side length, from 8 up to the GPU texture edge, at most 16,384. A size the GPU cannot allocate steps down. Texture state is about 1.7 GB at 4,096 and about 7 GB at 8,192. Without float render targets the cap stays 2,048. The figure beside the box is its square, the number of systems |
| Initial data | body positions, speeds, headings, G, and softening. The menu on each row chooses Fixed, Horizontal, or Vertical. Exactly one row is each axis. A fixed row's slider is its value; an axis row's minimum and maximum are the range painted across the image. Positions default to (−1, 0), (0, 0), and (1, 0), on sliders from −2 to 2. Headings are edited in degrees. `?x=v2&y=G` restores a pair |
| Follow CM | camera rides with the selected system's barycenter |
| Dynamic timestep computation | shorten the step while a pair is close, so a very small softening does not blow up. The time-step slider stays the longest step. `?adaptive=1` turns it on |

The integrator is leapfrog (kick–drift–kick) with Plummer-softened inverse-square gravity in the plane. With dynamic timestep computation on, each system shortens its step during a close passage, and the time-step slider stays the longest step. On a machine with float render targets the grid runs on the GPU, one pixel per system. Otherwise it falls back to several web workers, one band of rows each, with a cap of 2,048, so a large resolution does not freeze the page.
