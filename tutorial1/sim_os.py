from scalesim.scale_sim import scalesim

topo = "/test.csv"
config = "/scale_os.cfg"
lay = "/layout_test.csv"

sim = scalesim(
    save_disk_space=True, verbose=True,
    config=config, topology=topo, layout=lay
)

sim.run_scale()