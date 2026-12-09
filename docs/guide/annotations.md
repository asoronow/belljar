# Working with annotations

If you want to use the annotations in your own workflows, you can load them with Python's built-in pickle library and NumPy.

An annotation is an array of 32-bit unsigned integers. Each element is the Allen Atlas region id at that pixel of your aligned tissue. Each id is mapped to its region in the file `structure_graph.json`, in the `csv` folder of the repository.

Bell Jar uses the `id` field for its annotations, not the `atlas_id` field.

```
import pickle
import numpy as np

with open("Annotation_MyBrain_s001.pkl", "rb") as file:
    annotation = pickle.load(file)

# Do stuff with the annotation
```
