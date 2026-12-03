

# Generalizing `world.py`

If I want the rules of the world inside main, then that is possible. We will basically just be creating a graph of states and actions that transition between them.

In order to achieve this, we should bring the identifier enum inside main. Using just strings for everything feels like a bad way of doing things. But that is not really important.

- The state is determined by the `K` enum. That is fully inside `main`
- The "actions" state a contract between preconditions and effects. In `main`, we can create formula's for common actions so we can reuse them. In the end, they will all be dumped onto `World`. These actions are also part of the world. Removing an action removes a possibility. Breaking a door might just remove its move action, but opens it up for a destroy action.
- Rooms are just identifiers that directly link to a state variable.
- A `move` action can be added to indicate free movement.
- A passage action (varying names) can be added by a passage to also transfer between two locations.
- A passage is an object in the world, also giving a part in world state.
- A key is an object in the world, hence part of world state.
- Fundamentally, all that is needed to create a general setup is state variables and
 actions linking between states. So in any situation, as long as the actions properly reflect the intent, things behave correctly.


# Next steps

 Now that we have the planner in a general form (having extracted the actions from the world builder), we can try to make the world building more pleasant. There are some limitations to our system that should be addressed too:

 - Allow discovery by only planning with objects that are known to exist. If an action takes us to a location that is not known, assume that the location can satisfy all problems.
 - The agent currently reasons with effects/preconditions that it *knows*. It would be better if these effects/preconditions were also part of the knowledge chain. I.e a door could change its lock mechanism as part of the world, and the agent would still have the previous belief. This is possible of objects can control their actions during runtime, and the agent maintains its own copy of the actions.
 - The general philosophy should be that everything that is part of the world should be duplicated by the agent, to model its own inner though. Currently that is world state, but thus also actions/conditions themselves. 
 - There has to be a mechanism for the agent to explore actions. It sees a door when entering the room, adding an internal action for moving through it. But when it tries to do so (effectively getting closer and inspecting it), it notices that the door has a lock. Now the action for unlocking/locking should be added back.
 - Letting each action that is *executed* return knowledge about it, that can be integrated in a knowledge base is a way to get this done.
