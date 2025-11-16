import functions_framework
from flask import jsonify, Flask
import requests
import json
from typing import List, Dict, Any
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import haversine_distances
import io
from contextlib import redirect_stdout
import base64

app = Flask(__name__)

@functions_framework.http
def Example(request):
    """HTTP cloud function that gets local fuel prices
    Args:
        request (flask.Request): The request object.
        <https://flask.palletsprojects.com/en/1.1.x/api/#incoming-request-data>
    Returns:
        A Flask response object
    """

    fuel_type = request.args.get('fuelType')
    latitude = request.args.get('latitude')
    longitude = request.args.get('longitude')


    if latitude is None or longitude is None:
        return jsonify(error="No location given."), 400

    API_ENDPOINTS = {
        "Ascona Group": "https://fuelprices.asconagroup.co.uk/newfuel.json",
        "Asda": "https://storelocator.asda.com/fuel_prices_data.json",
        "bp": "https://www.bp.com/en_gb/united-kingdom/home/fuelprices/fuel_prices_data.json",
        "Esso Tesco Alliance": "https://fuelprices.esso.co.uk/latestdata.json",
        "JET Retail UK": "https://jetlocal.co.uk/fuel_prices_data.json",
        "Karan Retail Ltd": "https://api.krl.live/integration/live_price/krl",
        "Morrisons": "https://www.morrisons.com/fuel-prices/fuel.json",
        "Moto": "https://moto-way.com/fuel-price/fuel_prices.json",
        "Motor Fuel Group": "https://fuel.motorfuelgroup.com/fuel_prices_data.json",
        "Rontec": "https://www.rontec-servicestations.co.uk/fuel-prices/data/fuel_prices_data.json",
        "Sainsbury's": "https://api.sainsburys.co.uk/v1/exports/latest/fuel_prices_data.json",
        "SGN": "https://www.sgnretail.uk/files/data/SGN_daily_fuel_prices.json",
        "Shell": "https://www.shell.co.uk/fuel-prices-data.html",
        "Tesco": "https://www.tesco.com/fuel_prices/fuel_prices_data.json"
    }

    def fetch_and_combine_data(timeout: int =3):
        """
        Calls fuel price APIs, processes successful JSON responses, and
        combines all results into a dataframe.

        Args:
            timeout: The maximum time (in seconds) to wait for a server response.

        Returns:
            A tuple of (
            - A list of dictionaries summarizing the success/failure of each fetch.
            - A dataframe containing the responses.
            )
        """

        print("Starting data aggregation...")

        all_combined_api_data: List = []

        # This list holds the summary of operations (for printing to console)
        operation_summary: List[Dict[str, Any]] = []

        default_headers = {
            'User-Agent': 'FuelDataAggregator/1.0 (Data Collection)',
            'Accept': 'application/json'
        }

        # Iterate over the defined API endpoints
        for retailer, url in API_ENDPOINTS.items():
            print(f"-> Fetching data for: {retailer}...")

            # Initialize the result dictionary for console output
            result: Dict[str, Any] = {
                "retailer": retailer,
                "url": url,
                "status_code": -1,
                "success": False,
                "export_status": "Not Exported",
                "error_message": None
            }

            try:
                response = requests.get(url, timeout=timeout, headers=default_headers)

                result["status_code"] = response.status_code

                if response.ok:
                    try:
                        api_data = response.json()

                        # Store the actual combined data in the clean list
                        for station in api_data['stations']:
                            all_combined_api_data.append(station)

                        result["success"] = True
                        result["export_status"] = "Collected"
                        print("   [SUCCESS] Data collected.")

                    except json.JSONDecodeError:
                        result["error_message"] = f"Failed to decode JSON. Raw content starts with: {response.text[:50]}"
                        print(f"   [Warning] Failed to decode JSON for {retailer}. Skipping collection.")

                else:
                    # HTTP status code was 4xx or 5xx
                    result["error_message"] = f"HTTP Error {response.status_code}: {response.reason}"

            except requests.exceptions.RequestException as e:
                # Catch network errors (Timeout, ConnectionError, etc.)
                result["error_message"] = f"Request error: {e.__class__.__name__}"

            operation_summary.append(result)

        if all_combined_api_data:
            df = pd.json_normalize(all_combined_api_data)

        else:
            print("\nNo data was successfully collected.")

        print(df.head(10))

        return (operation_summary, df)



    def calculate_distance_column(df: pd.DataFrame, target_lat: float, target_lon: float) -> pd.DataFrame:
        """
        Calculates the Haversine distance between each fuel station and a single
        target coordinate point, adding the result as a new column 'distance_km'.

        Args:
            df: The input DataFrame containing 'location.latitude' and 'location.longitude'.
            target_lat: The latitude of the reference point (e.g., current user location).
            target_lon: The longitude of the reference point.

        Returns:
            The DataFrame with the new 'distance_km' column added.
        """
        if df.empty:
            print("Warning: DataFrame is empty, skipping distance calculation.")
            return df

        # 1. Extract coordinates from DataFrame and convert to RADIANS
        # Haversine distance functions require input in radians
        df['location.latitude'] = pd.to_numeric(df['location.latitude'], errors='coerce')
        df['location.longitude'] = pd.to_numeric(df['location.longitude'], errors='coerce')
        # Extract station coordinates in degrees
        station_coords_deg = df[['location.latitude', 'location.longitude']].values
        # Convert to radians
        station_coords_rad = np.radians(station_coords_deg)

        # 2. Define the target coordinate (user's location) and convert to RADIANS
        target_coord_deg = np.array([[target_lat, target_lon]])
        target_coord_rad = np.radians(target_coord_deg)

        # 3. Calculate Haversine Distance
        # haversine_distances computes the distance in units of Earth's radius
        distance_in_radii = haversine_distances(station_coords_rad, target_coord_rad)

        # 4. Convert units from radians to kilometers
        EARTH_RADIUS_KM = 6371  # Approximate Earth radius in kilometers
        distances_km = distance_in_radii * EARTH_RADIUS_KM

        # distance_in_radii is a 2D array (N x 1), so flatten it to a 1D Series
        df['distance_km'] = distances_km.flatten()

        return df

    output_capture = io.StringIO()

    summary_data = fetch_and_combine_data()

    with redirect_stdout(output_capture):
        print("\n--- Summary of Fetch and Combination Results ---")

        # Iterate through the summary data
        successful_count = 0
        for data in summary_data[0]:
            data_status = "SUCCESS" if data['success'] else "FAILED"
            if data['success']:
                successful_count += 1

            print(f"[{data_status}] {data['retailer']:<20} | Outcome: {data['export_status']:<25} | Error: {data['error_message'] or 'None'}")

        print(f"\nTotal successful datasets collected: {successful_count}/{len(API_ENDPOINTS)}")

        df_with_distances = calculate_distance_column(summary_data[1], float(latitude), float(longitude))
        sorted_df = df_with_distances.sort_values(by='distance_km', ascending=True)

        return_columns = [
            'brand',
            'address',
            'postcode',
            'distance_km'
        ]

        if fuel_type == "petrol":
            return_columns.extend([
            'prices.E10',
            'prices.E5'
            ])
        elif fuel_type == "diesel":
            return_columns.extend([
            'prices.SDV',
            'prices.B7'
            ])
        else:
            return_columns.extend([
            'prices.E10',
            'prices.E5',
            'prices.SDV',
            'prices.B7'
            ])

        print(sorted_df.head(12)[return_columns])

    output_string = output_capture.getvalue().encode('utf-8')
    encoded_string = base64.b64encode(output_string)
    result = {'document_name' : 'local fuel prices',
              'content_type': 'markdown_base64',
              'content': encoded_string.decode('utf-8'),
              'raw_content': output_capture.getvalue()}
    return jsonify(result)


if __name__ == "__main__":
    from werkzeug.serving import run_simple

    import functions_framework
    app = functions_framework.create_app(target="Example")

    run_simple('0.0.0.0', 8080, app, use_debugger=True, use_reloader=True)