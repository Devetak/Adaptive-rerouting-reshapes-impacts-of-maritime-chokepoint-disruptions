# Third-Party Licenses

This project includes or depends on the following third-party components.

---

## cJSON
- Source: https://github.com/DaveGamble/cJSON
- Version: vendored (see third_party/cjson/cJSON.c, third_party/cjson/cJSON.h)
- License: MIT
- Scope: runtime (vendored source)
- Used in: JSON parsing (C layer)

License text:

Copyright (c) 2009-2017 Dave Gamble and cJSON contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

---

## Boost
- Source: https://www.boost.org/
- Version: system-installed (not vendored)
- License: Boost Software License 1.0
- Scope: runtime/build
- Used in: graph/hash functionality

---

## scikit-build-core
- Source: https://github.com/scikit-build/scikit-build-core
- Version: via pyproject.toml
- License: BSD-3-Clause
- Scope: build
- Used in: Python packaging backend

---

## ninja
- Source: https://ninja-build.org/
- Version: system / wheel build env
- License: Apache 2.0
- Scope: build
- Used in: build tool for wheels

---

## Runtime data
- Source: project-provided
- License: MIT
- Scope: the network, port legend, five vessel-type Markov tables and TIDES configuration in `data/`.
- Redistribution: permitted under MIT
