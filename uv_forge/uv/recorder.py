"""Notes what an unwrap found and decided, so that the viewport can play it back: the face, the guides, then the seams
by the reason they are there. Only numbers are kept, places are read from the mesh when the playback starts."""

STAGES = {
    'hard': "Hard edges and material borders",
    'regions': "Borders between your guides",
    'parts': "Where parts come off",
    'slits': "Slits that let islands lie flat",
}


class Record:
    """What there is to show on one object.

    face     mask of its polygons on the face or None
    areas    [(kind, mask of polygons)] of the area guides
    labels   names of the guide regions or None, region, reach: number of the region of every polygon or -1, its
    distance
             from the marker 0..1
    stages   {key of :data:`STAGES`: mesh edges}
    """

    def __init__(self):
        self.face = self.labels = self.region = self.reach = None
        self.areas, self.stages = [], {}


class Recorder(dict):
    """object name -> :class:`Record`"""

    def of(self, obj):
        return self.setdefault(obj.name, Record())
