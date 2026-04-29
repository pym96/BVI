# Project: Neural Mesh Splatting

## 1. Task Context
- **Goal**: 实现只靠neural texture color的代码，先不包含base color 
- **Tech Stack**: Python (PyTorch), C++, Custom CUDA kernels (Metaprogramming heavily used).

## 2. Current TODOs
- [x] Step 1: 修改./submodules/diff-ntm-rasterization/diff_ntm_rasterization/__init__.py，让它只输出neural texture color，不输出base color。
- [x] Step 2: 我之前预留了RenderFlag, 利用enum来设定了不同的状态，但我还没有实现，你可以帮我实现一下。
- [x] Step 3: 不同的pattern, 应该有不同的workflow，比如renderFlag = neural texture时，生成 base color 而存在的整个数据流、计算图和配置项全部切除


## 3. Strict Rules
- Do NOT modify the memory allocation logic in any `.cu`. If you have to, ask grant to me .
