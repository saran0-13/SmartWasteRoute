import streamlit as st
import pandas as pd
import numpy as np
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp
import folium
import matplotlib.pyplot as plt
import pickle
from datetime import datetime

# Helper functions
def compute_distance(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2) * 111

def generate_synthetic_data(num_bins, center_lat, center_lon, predicted_waste):
    try:
        depot = (center_lat, center_lon)
        bin_locations = [depot]
        for _ in range(num_bins):
            lat = center_lat + np.random.uniform(-0.05, 0.05)
            lon = center_lon + np.random.uniform(-0.05, 0.05)
            bin_locations.append((lat, lon))
        if predicted_waste is not None and len(predicted_waste) >= num_bins:
            bin_waste = [w / 1000.0 for w in predicted_waste[:num_bins]]
            st.write("Using predicted waste (tons):", bin_waste)
        else:
            total_waste = 100
            bin_waste = np.random.uniform(total_waste / (num_bins * 2), total_waste / num_bins, num_bins).tolist()
            st.write("Using synthetic waste (tons):", bin_waste)
        bin_waste.insert(0, 0)
        return bin_locations, bin_waste
    except Exception as e:
        st.error(f"Error in generate_synthetic_data: {str(e)}")
        return None, None

def create_map(bin_locations, route, congestion_factor, bin_waste):
    m = folium.Map(location=bin_locations[0], zoom_start=14)
    folium.Marker(bin_locations[0], popup='Depot (0 tons)', icon=folium.Icon(color='red')).add_to(m)
    for i in range(1, len(bin_locations)):
        folium.Marker(bin_locations[i], popup=f'Bin {i}: {bin_waste[i]:.2f} tons', icon=folium.Icon(color='blue')).add_to(m)
    folium.Circle(bin_locations[0], radius=1000, color='red' if congestion_factor > 0.5 else 'green',
                  fill=True, popup=f'Congestion: {congestion_factor:.2f}').add_to(m)
    if route:
        route_coords = [bin_locations[i] for i in route]
        folium.PolyLine(route_coords, color='purple', weight=5, opacity=0.8).add_to(m)
    map_file = 'route_map.html'
    m.save(map_file)
    return map_file

def optimize_routes(bin_locations, congestion_factor):
    try:
        num_locations = len(bin_locations)
        time_matrix = np.zeros((num_locations, num_locations))
        for i in range(num_locations):
            for j in range(num_locations):
                if i != j:
                    dist = compute_distance(bin_locations[i], bin_locations[j])
                    time_matrix[i][j] = dist / 50 * (1 + congestion_factor)
        if np.any(np.isnan(time_matrix)) or np.any(np.isinf(time_matrix)):
            return None, None, None, "Error: Invalid time matrix values (NaN or Inf)"
        data = {'time_matrix': time_matrix, 'num_vehicles': 1, 'depot': 0}
        manager = pywrapcp.RoutingIndexManager(len(data['time_matrix']), data['num_vehicles'], data['depot'])
        routing = pywrapcp.RoutingModel(manager)
        def time_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return int(data['time_matrix'][from_node][to_node] * 60)
        transit_callback_index = routing.RegisterTransitCallback(time_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        search_parameters.time_limit.seconds = 10
        solution = routing.SolveWithParameters(search_parameters)
        if not solution:
            return None, None, None, "Error: No solution found by TSP solver."
        route = []
        total_time = solution.ObjectiveValue() / 60
        total_distance = 0
        index = routing.Start(0)
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            route.append(node)
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            total_distance += time_matrix[manager.IndexToNode(previous_index)][manager.IndexToNode(index)] * 50 / (1 + congestion_factor)
        route.append(0)
        return route, total_time, total_distance, None
    except Exception as e:
        return None, None, None, f"Error in TSP optimization: {str(e)}"

# Streamlit app
st.title("SmartWasteRoute: Traffic-Aware Waste Collection Optimization")
st.write("Upload datasets and set parameters to optimize waste collection routes.")

waste_file = st.file_uploader("Upload Waste Dataset (CSV)", type="csv")
traffic_file = st.file_uploader("Upload Traffic Dataset (CSV, optional)", type="csv")
prediction_date = st.text_input("Prediction Date (YYYY-MM-DD)", value=str(datetime.now().date()))
num_bins = st.slider("Number of Waste Bins", 5, 20, 10)
center_lat = st.number_input("Center Latitude (e.g., Bangalore)", value=12.9716)
center_lon = st.number_input("Center Longitude", value=77.5946)

if st.button("Optimize Route"):
    try:
        # Validate inputs
        num_bins = int(num_bins)
        if num_bins < 1:
            st.error("Error: Number of bins must be positive.")
            st.stop()
        if not (-90 <= center_lat <= 90):
            st.error("Error: Invalid latitude (must be -90 to 90).")
            st.stop()
        if not (-180 <= center_lon <= 180):
            st.error("Error: Invalid longitude (must be -180 to 180).")
            st.stop()
        try:
            prediction_date = pd.to_datetime(prediction_date)
        except:
            st.error("Error: Invalid prediction date format (use YYYY-MM-DD).")
            st.stop()

        # Load model and preprocessor
        try:
            with open('Model.pkl', 'rb') as f:
                model = pickle.load(f)
            with open('Preprocessor.pkl', 'rb') as f:
                preprocessor = pickle.load(f)
                le_area = preprocessor['le_area']
                le_waste_type = preprocessor['le_waste_type']  # Fixed key
        except FileNotFoundError as e:
            st.error(f"Error: Missing file {str(e)}. Ensure Model.pkl and Preprocessor.pkl are in D:\SmartWasteRoute.")
            st.stop()

        # Process waste predictions
        if not waste_file:
            st.error("Error: Please upload daily_solid_waste.csv.")
            st.stop()
        waste_df = pd.read_csv(waste_file)
        required_cols = ['ticket_date', 'net_weight_kg', 'area', 'waste_type']
        if not all(col in waste_df.columns for col in required_cols):
            st.error(f"Error: Waste dataset must contain columns: {required_cols}")
            st.stop()
        # Prepare prediction data from waste_df
        try:
            pred_data = waste_df[['area', 'waste_type']].drop_duplicates().copy()
            pred_data['prediction_date'] = prediction_date
            pred_data['prediction_date'] = pd.to_datetime(pred_data['prediction_date'], errors='coerce')
            if pred_data['prediction_date'].isna().any():
                st.error("Error: Invalid prediction date in processing.")
                st.stop()
            pred_data['day_of_week'] = pred_data['prediction_date'].dt.dayofweek
            pred_data['month'] = pred_data['prediction_date'].dt.month
            try:
                pred_data['area_encoded'] = le_area.transform(pred_data['area'])
                pred_data['waste_type_encoded'] = le_waste_type.transform(pred_data['waste_type'])
            except ValueError as e:
                st.error(f"Error: Invalid values in waste dataset. Ensure 'area' and 'waste_type' match training data. Details: {str(e)}")
                st.stop()
        except Exception as e:
            st.error(f"Error processing waste data: {str(e)}")
            st.stop()
        features = ['area_encoded', 'waste_type_encoded', 'day_of_week', 'month']
        predicted_waste = model.predict(pred_data[features])
        average_waste = np.mean(predicted_waste) / 1000.0
        st.write("Predicted Waste (kg):", predicted_waste[:5])
        st.write("Average Waste (tons):", average_waste)

        # Process traffic data
        if traffic_file:
            traffic_df = pd.read_csv(traffic_file)
            required_cols = ['DateTime', 'Vehicles']
            if not all(col in traffic_df.columns for col in required_cols):
                st.error(f"Error: Traffic dataset must contain columns: {required_cols}")
                st.stop()
            traffic_df['DateTime'] = pd.to_datetime(traffic_df['DateTime'], errors='coerce')
            if traffic_df['DateTime'].isna().any():
                st.error("Error: Invalid DateTime format in traffic dataset")
                st.stop()
            max_vehicles = traffic_df['Vehicles'].max()
            if max_vehicles == 0 or np.isnan(max_vehicles):
                st.error("Error: Invalid Vehicles values in traffic dataset")
                st.stop()
            congestion = traffic_df['Vehicles'].mean() / max_vehicles
        else:
            congestion = 0.5

        # Generate synthetic data and optimize route
        bin_locations, bin_waste = generate_synthetic_data(num_bins, center_lat, center_lon, predicted_waste)
        if bin_locations is None:
            st.error("Error generating synthetic data.")
            st.stop()
        route, total_time, total_distance, error = optimize_routes(bin_locations, congestion)
        if error:
            st.error(error)
            st.stop()

        # Display outputs
        st.subheader("Route and Metrics")
        st.write(f"Optimized TSP Route: {' -> '.join(map(str, route))}\nTotal Time: {total_time:.2f} minutes\nTotal Distance: {total_distance:.2f} km")
        st.subheader("Waste Bin Data")
        waste_table = pd.DataFrame({
            'Bin': [f'Bin {i}' if i > 0 else 'Depot' for i in range(len(bin_waste))],
            'Waste (tons)': [f'{w:.2f}' for w in bin_waste],
            'Latitude': [loc[0] for loc in bin_locations],
            'Longitude': [loc[1] for loc in bin_locations]
        })
        st.dataframe(waste_table)
        st.subheader("Interactive Route Map")
        map_file = create_map(bin_locations, route, congestion, bin_waste)
        st.components.v1.html(open(map_file).read(), height=500)
        st.subheader("Performance Metrics")
        fig, ax = plt.subplots()
        metrics = ['Total Time (min)', 'Total Distance (km)']
        values = [total_time, total_distance]
        colors = ['#36A2EB', '#FF6384']
        ax.bar(metrics, values, color=colors)
        ax.set_ylabel('Value')
        ax.set_title('Performance Metrics')
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Unexpected error: {str(e)}")