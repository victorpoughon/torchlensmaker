> [!WARNING]
> **Torch Lens Maker development has been discontinued and this repository is now archived.**

# Torch Lens Maker

Welcome to **Torch Lens Maker**, an open-source Python library for
differentiable geometric optics based on [PyTorch](https://pytorch.org/).
Currently a very experimental project, the goal is to be able to design complex
real-world optical systems (lenses, mirrors, etc.) using modern computer code
and state-of-the art numerical optimization.

```python
import torchlensmaker as tlm

optics = tlm.Sequential(
    tlm.ObjectAtInfinity(beam_diameter=10, angular_size=20),
    tlm.Gap(15),
    tlm.RefractiveSurface(
        tlm.SphereByCurvature(diameter=25, C=1 / -45.0), materials=("air", "BK7")
    ),
    tlm.Gap(3),
    tlm.RefractiveSurface(
        tlm.SphereByCurvature(diameter=25, C=tlm.parameter(1 / -20)),
        materials=("BK7", "air"),
    ),
    tlm.Gap(100),
    tlm.ImagePlane(50),
)

tlm.optimize(optics, tlm.optim.Adam(optics.parameters(), lr=5e-4), 100)

tlm.show2d(optics, title="Landscape Lens")
```

![alt text](./docs/readme_images/landscape.png)

The core of the project is *differentiable geometric optics*: 3D collision
detection and the laws of optics implemented in [PyTorch](https://pytorch.org/).
PyTorch provides world-class automatic differentiation, and access to
state-of-the-art numerical optimization algorithms with GPU support.

The key idea is that there is a strong analogy to be made between layers of a
neural network, and optical elements in a so-called *sequential optical system*.
If we have a compound optical system made of a series of lenses, mirrors, etc.,
we can pretend that each optical element is the layer of a neural network. The
data flowing through this network are not images, sounds, or text, but rays of
light! Each layer affects light rays depending on its internal parameters
(surface shape, refractive material...) and following the very much non-linear
Snell's law. Inference, or the forward model, is the optical simulation where
given some input light, we compute the system's output light. Training, or
optimization, is finding the best shapes for lenses to focus light where we want&nbsp;it.


|                   |          **Neural Network**          |        **Optical system**         |
| ----------------: | :----------------------------------: | :-------------------------------: |
|          **Data** |         Images, Text, Audio          |            Light rays             |
|        **Layers** |         Conv2d, Linear, ReLU         |    Refraction, Reflection, Gap    |
| **Loss Function** | Prediction error to labeled examples | Focusing error in the image plane |


The magic is that we can pretty much use `torch.nn` and `nn.Module` directly,
stacking lenses and mirrors as if they were `Conv2d` and `ReLU`. Then, pass the
whole thing through a standard PyTorch `optimize()` to find the optimal values
for parametric surfaces, and designing lenses is surprisingly like training a
neural network! Once this is implemented, you get 'for free' the massive power
of modern open-source machine learning tooling: automatic differentiation,
optimization algorithms, composability, GPU training, distributed training, and
more.

On top of that, after having tried software like
[build123](https://build123d.readthedocs.io/en/latest/) and
[OpenSCAD](https://openscad.org/), I strongly believe that writing code is a very
powerful way to design mechanical 3D systems and this project is an exploration
of that, but for optical systems.

## Funding

This project was funded through [NGI0 Commons Fund](https://nlnet.nl/commonsfund), a fund established by [NLnet](https://nlnet.nl) with financial support from the European Commission's [Next Generation Internet](https://ngi.eu) program. Learn more at the [NLnet project page](https://nlnet.nl/project/Torch-LensMaker).

[<img src="https://nlnet.nl/logo/banner.png" alt="NLnet foundation logo" width="20%" />](https://nlnet.nl)
[<img src="https://nlnet.nl/image/logos/NGI0_tag.svg" alt="NGI Zero Logo" width="20%" />](https://nlnet.nl/commonsfund)

## Features

Design principles and features (SOME OF THESE ARE WORK IN PROGRESS):

* **Geometric optics**: Light rays are straight lines in absolute space. If they
  hit a surface, they can reflect, refract or stop.
* **No approximations**: Perfect geometric accuracy up to floating point
  precision (currently f32 or f64).
* **Sequential mode**: The order in which rays interact with optical elements
  must be known. This constraint is heavily mitigated by the fact that the
  entire optical model is a pure Python program, and the PyTorch compute graph
  is dynamic, so parameterization is very powerful.
* **Beautiful code**: Torch Lens Maker is code based optical CAD software. The
  design of a software library should aim to make code easy to read, not easy to
  write. So great care is being taken to make the API as beautiful as possible.
* **Dimension generic code**: Modeling is generic over the number of dimensions
  (2 or 3). It is only when sampling the system that dimension is fixed. This
  bridges the gap between 2D ray diagrams and full 3D raytracing with the same
  code. (Non axially symmetric systems can still be modeled, but then 2D
  raytracing isn't available).
* **Flexible surface definition framework**. Any surface definition can be
  easily added in explicit or implicit form: 2D or 3D, axially symmetric or not.
* **Export 3D models for manufacturing** Using
  [build123d](https://build123d.readthedocs.io/en/latest/), lens models can be
  exported to 3D manufacturing formats (STEP, STL, etc.)
* **Forward and inverse kinematics**: Optical elements positions in world space
  are defined on a kinematic tree. This enables joint optimization of surface
  shapes, positions and rotations, effectively acting as an inverse kinematics
  solver.
* **Web viewer**: [tlmviewer](https://github.com/victorpoughon/tlmviewer) is a
  3D viewer component for Torch Lens Maker. It is a TypeScript project based on
  ThreeJS and is developed side-by-side with the python package.

<hr/>

For more info, check out [Torch Lens Maker documentation](https://victorpoughon.github.io/torchlensmaker/).

Torch Lens Maker is released under the [GPL-3.0 license](https://github.com/victorpoughon/torchlensmaker/blob/main/LICENSE).

Copyright © 2024-present [Victor Poughon](https://victorpoughon.fr).
