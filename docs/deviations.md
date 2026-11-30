# Differences from PyTorch

Each port aims to compute exactly what its PyTorch module computes, so that trained weights behave
the same. This page lists the places where that needs care. Some are properties of the original
design that are worth knowing. The rest are deliberate deviations, where the PyTorch code crashes,
can't be reproduced, or has a bug the port doesn't copy.

Each deviation that changes outputs has a test. Either the parity case runs in a configuration
where the two agree, or a property test covers the fixed behaviour.

## Content-based routing

This applies to Sinkhorn, Routing and Reformer.

--8<-- "README.md:routing"

## Deliberate deviations

--8<-- "README.md:deviations"

## Conventions

These aren't deviations. They are lucidrains' conventions, which differ from other common
implementations, and the port follows them.

--8<-- "README.md:conventions"
