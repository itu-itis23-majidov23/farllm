import sys, time
from ai2thor.controller import Controller
platform = sys.argv[1] if len(sys.argv) > 1 else "CloudRendering"
kw = {}
if platform == "CloudRendering":
    from ai2thor.platform import CloudRendering
    kw["platform"] = CloudRendering
t = time.time()
c = Controller(scene="FloorPlan15", agentCount=3, gridSize=0.25, width=300, height=300,
               visibilityDistance=1.5, snapToGrid=False, renderDepthImage=False, **kw)
print("boot", round(time.time() - t, 1), "s")
ev = c.last_event
print("n events", len(ev.events))
rp = c.step(action="GetReachablePositions").metadata["actionReturn"]
print("reachable", len(rp))
objs = ev.metadata["objects"]
print("objects", len(objs), sorted({o["objectType"] for o in objs})[:15])
apple = [o for o in objs if o["objectType"] == "Apple"][0]
t = time.time()
e = c.step(action="Teleport", position=rp[0], agentId=1)
print("teleport ok", e.metadata["lastActionSuccess"], e.metadata["errorMessage"][:80])
e = c.step(action="PickupObject", objectId=apple["objectId"], agentId=1, forceAction=True)
print("pickup ok", e.metadata["lastActionSuccess"], e.metadata["errorMessage"][:80])
print("held by agent1:", [o["objectId"] for o in e.events[1].metadata["objects"] if o["isPickedUp"]])
print("step time", round(time.time() - t, 3))
c.stop()
