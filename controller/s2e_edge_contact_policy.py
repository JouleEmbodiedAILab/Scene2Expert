"""Execute edge contacts for the final block of the ranked candidate set."""

from s2e_indexed_motions import Policy as Base
from s2e_edge_contacts import Edge
class Policy(Base):
    def perform(self,P,k):
        if k<96:
            yield from super().perform(P,k)
        else:
            self.motion_set=3;self.extra['picked']=int(k)
            yield from Edge.perform(self,P,k-96)
