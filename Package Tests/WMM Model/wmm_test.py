from wmm import wmm_calc
import time

model = wmm_calc()

lat = -33.9173
lon = 151.2093
alt = 0

year = 2026
month = 5
day = 15

"""
# set date properly
model.setup_time([year], [month], [day])
# set up the coordinates
model.setup_env([lat], [lon], [alt])

start_time = time.perf_counter()
values = model.get_all()
end_time = time.perf_counter()

elapsed_time = end_time - start_time
print(f"Elapsed time: {elapsed_time:.6f} seconds")

# set date properly
model.setup_time([year, year], [month, month], [day, day])
# set up the coordinates
model.setup_env([lat, lat], [lon, lon], [alt, alt])

start_time = time.perf_counter()
values = model.get_all()
end_time = time.perf_counter()

elapsed_time = end_time - start_time
print(f"Elapsed time: {elapsed_time:.6f} seconds")
"""

# set date properly
model.setup_time([year], [month], [day])
# set up the coordinates
model.setup_env([lat], [lon], [alt])

print(model.get_all())
