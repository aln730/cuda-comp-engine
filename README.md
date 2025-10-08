# CUDA-Computational Engine

## Implemented
- Vector addition and dot product with shared memory.  
- Matrix multiplication, Gaussian elimination, inversion, and exponentiation.  
- 2D convolution with shared-memory tiling for fast image processing.

## Concepts Learned
- Thread and block hierarchy, memory types (global, shared, constant).  
- Memory coalescing, bank conflict avoidance, synchronization, and warp efficiency.

TODO: implement a makefile and polish the project

```
   _,.----.                            ,---.                    ___    ,---.   ,--.--------.        ___                         
 .' .' -   \ .--.-. .-.-. _,..---._  .--.'  \            .-._ .'=.'\ .--.'  \ /==/,  -   , -\.-._ .'=.'\ .--.-. .-.-.  _.-.     
/==/  ,  ,-'/==/ -|/=/  /==/,   -  \ \==\-/\ \          /==/ \|==|  |\==\-/\ \\==\.-.  - ,-./==/ \|==|  /==/ -|/=/  |.-,.'|     
|==|-   |  .|==| ,||=| -|==|   _   _\/==/-|_\ |         |==|,|  / - |/==/-|_\ |`--`\==\- \  |==|,|  / - |==| ,||=| -|==|, |     
|==|_   `-' \==|- | =/  |==|  .=.   |\==\,   - \        |==|  \/  , |\==\,   - \    \==\_ \ |==|  \/  , |==|- | =/  |==|- |     
|==|   _  , |==|,  \/ - |==|,|   | -|/==/ -   ,|        |==|- ,   _ |/==/ -   ,|    |==|- | |==|- ,   _ |==|,  \/ - |==|, |     
\==\.       /==|-   ,   /==|  '='   /==/-  /\ - \       |==| _ /\   /==/-  /\ - \   |==|, | |==| _ /\   |==|-   ,   /==|- `-._  
 `-.`.___.-'/==/ , _  .'|==|-,   _`/\==\ _.\=\.-'       /==/  / / , |==\ _.\=\.-'   /==/ -/ /==/  / / , /==/ , _  .'/==/ - , ,/ 
            `--`..---'  `-.`.____.'  `--`               `--`./  `--` `--`           `--`--` `--`./  `--``--`..---'  `--`-----'
