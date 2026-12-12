# Data API

These dataclasses represent the normalized dataset consumed by the models.
For a JSON example, see the [data guide](../user-guide/data.md).

## Dataset container

```{eval-rst}
.. autoclass:: libkt.data.schema.Dataset
   :members: from_dict, question_by_id, skill_by_id, update_skill_graph, num_skills, num_questions, num_rubrics, num_students
```

## Dataset records

```{eval-rst}
.. automodule:: libkt.data.schema
   :members: Skill, Rubric, Question, Response, TimeStep, StudentRecord
   :member-order: bysource
```
