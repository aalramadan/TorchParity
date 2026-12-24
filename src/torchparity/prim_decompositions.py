from torch._inductor.inductor_prims import fma

# Dynamo writes addcdiv_ and addcmul_ with a value as this prim of Inductor for every backend.
PRIM_DECOMPOSITIONS = {fma: lambda a, b, c: a * b + c}
