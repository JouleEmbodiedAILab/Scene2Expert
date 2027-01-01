"""Original simulation background IDs for randomized surface synthesis. Never imported at deployment."""
from s2e_render_keypoints import *
def mask(e):
    m=e.sim.model
    if not hasattr(e,'_surface'):
        label=[]
        for j in range(m.ngeom):
            b=int(m.geom_bodyid[j]);name=str(m.body_id2name(b)).lower()
            g=str(m.geom_id2name(j)).lower()
            label.append(int(b==0 or 'table' in name or name in ('floor','room','wall','arena','desk')or g.startswith(('floor','wall','table_','ground'))))
        e._surface=np.asarray(label+[1],np.uint8)
    import mujoco
    # Read packed geometry IDs with an explicit int32 promotion on NumPy 2.
    ctx=e.sim._render_context_offscreen
    ctx.render(128,128,camera_id=m.camera_name2id(EYE),segmentation=True)
    raw=np.zeros((128,128,3),dtype=np.uint8)
    mujoco.mjr_readPixels(raw,None,mujoco.MjrRect(0,0,128,128),ctx.con)
    nums=raw.astype(np.int32) @ np.array([1,256,65536],np.int32)
    lut=np.ones(ctx.scn.ngeom+1,np.uint8)
    for i in range(ctx.scn.ngeom):
        gj=ctx.scn.geoms[i]
        if gj.segid>=0 and gj.objtype==int(mujoco.mjtObj.mjOBJ_GEOM):lut[gj.segid+1]=e._surface[gj.objid]
    return lut[np.where(nums<=ctx.scn.ngeom,nums,0)]
if __name__=='__main__':
    for s,i in [(0,0),(1,5),(2,0),(3,4),(3,9)]:
        e=open_scene(s,i,220151+s*1000+i)
        try:
            o=settle(e);observe(e,o,np.array(VIEWS[group(s,i)][0]))
            im=rgb(e);m=mask(e)
            print('surface',s,i,m.shape,m.mean(),flush=True)
        except BaseException:
            import traceback
            traceback.print_exc();sys.stderr.flush();os._exit(3)
        finally:e.close()
