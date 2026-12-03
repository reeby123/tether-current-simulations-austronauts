from vispy import scene, app
from vispy.scene import visuals
import numpy as np

NUM_POINTS = 360 # Number of points to use per orbit
Earth_Rad = 6371e3

class VispyRenderer:
    """
    ---------------------------------------------------------------------------------------------------------------------
    The renderer is given a set of orbits to render, and is responsible for setting up the canvas and 
    drawing the orbits, but also has the ability to add and remove orbits after initialization.
    ---------------------------------------------------------------------------------------------------------------------
    """

    """
    ---------------------------------------------------------------------------------------------------------------------
    Initialization:
    Sets up the canvas and view, and renders the earth and the initial orbits.

    Inputs:
    - orbits: A list of tuples in the form (keplerian_elements, colour)
              - keplerian_elements: A list of the 6 keplerian elements (a, e, i, raan, arg_periapsis, true_anomaly)
              - colour: A string representing the color of the orbit (e.g. 'red', 'blue', etc.)
    ---------------------------------------------------------------------------------------------------------------------
    """
    def __init__(self, orbits):
        # Setup
        # Create canvas with a viewbox to display
        self.canvas = scene.SceneCanvas(keys='interactive')
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.cameras.ArcballCamera(
            fov=0,
        )

        # Create earth as a sphere visual
        self.sphere = visuals.Sphere(radius=1, method='latitude', parent=self.view.scene)
        
        self.orbits = orbits;
        for i in range(len(self.orbits)):
            name, keplerian_elements, colour = self.orbits[i]
            points = self.keplerian_to_cartesian(keplerian_elements, NUM_POINTS)
            self.orbits[i] = (name, keplerian_elements, colour, visuals.Line(pos=points, color=colour, parent=self.view.scene))

        self.view.camera.set_range()

    """
    ---------------------------------------------------------------------------------------------------------------------
    METHODS:
    - add_orbit_keplerian
      This method takes in keplerian elements and a color, converts the keplerian elements
      to cartesian coordinates, and adds a new line visual to the canvas to represent the new orbit.
      Inputs:
      - new_orbit: A tuple in the form (name, keplerian_elements, colour)
                   - name: A string representing the name of the orbit
                   - keplerian_elements: A list of the 6 keplerian elements (a, e, i, raan, arg_periapsis, true_anomaly)
                   - colour: A string representing the color of the orbit (e.g. 'red', 'blue', etc.)
    
    - remove_orbit
        This method takes in an index and removes the corresponding orbit from the canvas.
        Inputs:
        - index: An integer representing the index of the orbit to remove (starting from 0)
    ---------------------------------------------------------------------------------------------------------------------
    """
    def add_orbit_keplerian(self, new_orbit):
        points = self.keplerian_to_cartesian(new_orbit[1], NUM_POINTS)
        line = visuals.Line(pos=points, color=new_orbit[2], parent=self.view.scene)
        self.orbits.append(new_orbit + (line,))

    def add_orbit_points(self, name, points, colour):
        line = visuals.Line(pos=points, color=colour, parent=self.view.scene, connect='strip')
        self.orbits.append((name, None, colour, line))
    
    def remove_orbit(self, index):
        self.orbits[index][3].parent = None # Remove the line visual from the canvas
        self.orbits[index] = None # Remove the orbit from the list (set to None instead of deleting to avoid index issues)

    """
    ---------------------------------------------------------------------------------------------------------------------
    Helper functions:
    - keplerian_to_cartesian
        This method takes in a set of keplerian elements and converts them to cartesian coordinates.
        Inputs:
        - keplerian_elements: A list of the 6 keplerian elements (a, e, i, raan, arg_periapsis, true_anomaly)
    ---------------------------------------------------------------------------------------------------------------------
    """
    def keplerian_to_cartesian(self, keplerian_elements, num_points):
        a, e, i, raan, arg_periapsis, true_anomaly = keplerian_elements

        # List of true anomalies to calculate points for
        true_anomalies = (np.linspace(0, 360, num_points) + true_anomaly)

        # Calculate the radius for each true anomaly
        r = a * (1 - e**2) / (1 + e * np.cos(np.radians(true_anomalies)))

        # Calculate the position in the orbital plane
        orbital_plane_coords = [
            r * np.cos(np.radians(true_anomalies)),
            r * np.sin(np.radians(true_anomalies)),
            np.zeros_like(true_anomalies)
        ]

        # Rotation matrices for the inclination, RAAN, and argument of periapsis
        R_i = np.array([
            [1, 0, 0],
            [0, np.cos(np.radians(i)), -np.sin(np.radians(i))],
            [0, np.sin(np.radians(i)), np.cos(np.radians(i))]
        ])

        R_raan = np.array([
            [np.cos(np.radians(raan)), -np.sin(np.radians(raan)), 0],
            [np.sin(np.radians(raan)), np.cos(np.radians(raan)), 0],
            [0, 0, 1]
        ])

        R_arg = np.array([
            [np.cos(np.radians(arg_periapsis)), -np.sin(np.radians(arg_periapsis)), 0],
            [np.sin(np.radians(arg_periapsis)), np.cos(np.radians(arg_periapsis)), 0],
            [0, 0, 1]
        ])

        # Apply rotations to get cartesian coordinates
        cartesian_points = np.array(orbital_plane_coords)
        cartesian_points = R_raan @ R_i @ R_arg @ cartesian_points

        return cartesian_points.T

    def update(self, event):
        pass

    def run(self):
        self.canvas.show()
        app.run()