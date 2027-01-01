"""Dispatch an index from the motion ranking to a physical primitive.

Candidate indices identify offsets, orientations and motion sequences.
The measured target locations enter the motion program separately. The
same index can therefore lead to different trajectories across episodes."""

from s2e_motion_selection import Policy as First
from s2e_contact_geometry import Contact
from s2e_manipulation import Option
from s2e_transfer_geometry import Space
class Policy(First,Contact,Option):
    def perform(self,P,k):
        self.motion_set=k//32
        self.extra['picked']=int(k)
        yield from [Space,Contact,Option][self.motion_set].perform(self,P,k%32)
    def stow(self,a,b,k):
        yield from [Space,Contact,Option][self.motion_set].stow(self,a,b,k)
    def slide(self,a,b,k):
        yield from [Space,Contact,Option][self.motion_set].slide(self,a,b,k)
