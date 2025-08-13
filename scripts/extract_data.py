#!/usr/bin/env python3
"""
Extract and transform vehicle data from JSON API response into CSV format.
This script processes nested JSON data containing vehicle and contract info,
handling missing values and complex nested structures.
"""

import os
import sys
import json
import time
import logging
import pandas as pd
import numpy as np
from dotenv import load_dotenv
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

from scripts.config import DATA_PATH, DATA_API_PATH, DATA_MATRICES_PATH, MATRICES_LINKS_PATH




def create_session_with_retries():
    """Create a requests session with retry strategy."""
    session = requests.Session()
    
    # Define retry strategy
    retries = Retry(
        total=3,  # number of retries
        backoff_factor=1,  # wait 1, 2, 4 seconds between retries
        status_forcelist=[500, 502, 503, 504],  # retry on these HTTP status codes
        allowed_methods=["GET"]  # only retry on GET requests
    )
    
    # Add retry strategy to the session
    adapter = HTTPAdapter(max_retries=retries)
    session.mount('http://', adapter)
    session.mount('https://', adapter)
    
    return session

def load_data_api():
    """
    Load data from API for each entry in the matrices links file.
    Includes error handling and status code validation.

    Returns:
        list: List of API response data

    Raises:
        requests.exceptions.RequestException: If API request fails
        ValueError: If API returns non-200 status code
    """
    df_links = pd.read_excel(MATRICES_LINKS_PATH)

    api_url = os.environ.get("API_URL")
    if not api_url:
        raise ValueError("API_URL environment variable not set")

    data_api = []
    failed_requests = 0
    total_requests = len(df_links)
    
    # List to store failed request details
    failed_requests_data = {
        'row_index': [],
        'variant_id': [],
        'loueur': [],
        'url_file': [],
        'error_message': []
    }

    # Create session with retry strategy
    session = create_session_with_retries()

    for i in range(total_requests):

        print(f"Processing row {i+1} of {total_requests}")

        url_file = df_links.loc[i, 'url_file']
        variant_id = df_links.loc[i, 'variant_id']
        loueur = df_links.loc[i, 'loueur']

        # Define parameters for the API request
        params = {
            "url_file": url_file,
            "variant_id": variant_id,
            "loueur": loueur
        }

        max_attempts = 3
        current_attempt = 0
        wait_time = 5  # Initial wait time in seconds

        while current_attempt < max_attempts:
            try:
                if current_attempt > 0:
                    logging.info(
                        f"Retrying request (attempt {current_attempt + 1}/{max_attempts}) "
                        f"for variant_id: {variant_id} after {wait_time} seconds"
                    )
                    time.sleep(wait_time)
                    wait_time *= 2  # Exponential backoff

                response = session.get(api_url, params=params)
                
                if response.status_code == 200:
                    try:
                        response_data = response.json()
                        data_api.append(response_data)
                        logging.info(
                            f"Successfully fetched data for variant_id: {variant_id}, "
                            f"loueur: {loueur}"
                        )
                        break  # Success, exit the retry loop
                    except json.JSONDecodeError as e:
                        error_msg = f"JSON parsing error: {str(e)}"
                        if current_attempt == max_attempts - 1:  # Last attempt
                            failed_requests += 1
                            logging.error(
                                f"Failed to parse JSON response for variant_id: {variant_id}, "
                                f"loueur: {loueur}. Error: {error_msg}"
                            )
                            failed_requests_data['row_index'].append(i)
                            failed_requests_data['variant_id'].append(variant_id)
                            failed_requests_data['loueur'].append(loueur)
                            failed_requests_data['url_file'].append(url_file)
                            failed_requests_data['error_message'].append(error_msg)
                            break
                        current_attempt += 1
                        continue
                else:
                    error_msg = {
                        400: "Bad Request - Please check the request parameters",
                        401: "Unauthorized - Authentication required",
                        403: "Forbidden - You don't have permission to access this resource",
                        404: "Not Found - The requested resource doesn't exist",
                        500: "Internal Server Error - The server encountered an error",
                        502: "Bad Gateway - The server received an invalid response",
                        503: "Service Unavailable - The server is temporarily unavailable",
                        504: "Gateway Timeout - The server timed out"
                    }.get(response.status_code, f"HTTP {response.status_code}")
                    
                    if response.status_code < 500:  # Don't retry client errors (4xx)
                        failed_requests += 1
                        logging.error(
                            f"Client error for variant_id: {variant_id}, loueur: {loueur}. "
                            f"Status: {error_msg}"
                        )
                        failed_requests_data['row_index'].append(i)
                        failed_requests_data['variant_id'].append(variant_id)
                        failed_requests_data['loueur'].append(loueur)
                        failed_requests_data['url_file'].append(url_file)
                        failed_requests_data['error_message'].append(error_msg)
                        break  # Don't retry client errors
                    
                    if current_attempt == max_attempts - 1:  # Last attempt
                        failed_requests += 1
                        logging.error(
                            f"Server error for variant_id: {variant_id}, loueur: {loueur} "
                            f"after {max_attempts} attempts. Status: {error_msg}"
                        )
                        failed_requests_data['row_index'].append(i)
                        failed_requests_data['variant_id'].append(variant_id)
                        failed_requests_data['loueur'].append(loueur)
                        failed_requests_data['url_file'].append(url_file)
                        failed_requests_data['error_message'].append(error_msg)
                        break
                    
                    current_attempt += 1

            except requests.exceptions.RequestException as e:
                if current_attempt == max_attempts - 1:  # Last attempt
                    failed_requests += 1
                    error_msg = f"Network error: {str(e)}"
                    logging.error(
                        f"Network error for variant_id: {variant_id}, loueur: {loueur} "
                        f"after {max_attempts} attempts. Error: {error_msg}"
                    )
                    failed_requests_data['row_index'].append(i)
                    failed_requests_data['variant_id'].append(variant_id)
                    failed_requests_data['loueur'].append(loueur)
                    failed_requests_data['url_file'].append(url_file)
                    failed_requests_data['error_message'].append(error_msg)
                    break
                
                current_attempt += 1
                continue

    # Print summary of API requests
    successful_requests = total_requests - failed_requests
    logging.info(
        f"API Request Summary: {successful_requests}/{total_requests} successful, "
        f"{failed_requests} failed"
    )

    # Save failed requests to CSV if there were any failures
    if failed_requests > 0:
        failed_requests_df = pd.DataFrame(failed_requests_data)
        failed_requests_path = os.path.join(DATA_PATH, 'failed_requests.csv')
        failed_requests_df.to_csv(failed_requests_path, index=False)
        logging.info(f"Failed requests details saved to {failed_requests_path}")

    # save successful data in a json file
    with open(DATA_API_PATH, 'w') as f:
        json.dump(data_api, f)


def return_nan(value):
    if value is None:
        return np.nan
    else:
        return value


def load_json_data(file_path):
    """
    Load and validate JSON data from file.

    Args:
        file_path (str): Path to the JSON file

    Returns:
        list: Loaded JSON data
    """
    try:
        with open(file_path) as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            raise ValueError("JSON data must be a list")
        
        return data
    except FileNotFoundError:
        logging.error(f"Error: data_api.json not found in {file_path}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        logging.error(f"Error: Invalid JSON file: {e}")
        sys.exit(1)
    except ValueError as e:
        logging.error(str(e))
        sys.exit(1)


def extract_vehicle_data(data_api):
    """
    Extract vehicle and contract data from API response.

    Args:
        data_api (list): List of API response data

    Returns:
        dict: Dictionary containing extracted data
    """
    selection = {
        'loueur': [],
        'vehicle_variant_car_type': [],
        'vehicle_variant_segment': [],
        'vehicle_variant_motorization_id': [],
        'vehicle_variant_price_without_tax': [],
        'vehicle_variant_CV_horsepower': [],
        'vehicle_variant_co2_emissions': [],
        'vehicle_variant_power': [],
        'vehicle_variant_transmission': [],
        'vehicle_variant_lenght': [],
        'vehicle_variant_width': [],
        'vehicle_variant_height': [],
        'vehicle_variant_number_of_seats': [],
        'brand_name': [],
        'empty_weight_value': [],
        'contract_duration': [],
        'distance_km': [],
        'financial_rent': [],
        'monthly_maintenance': [],
        'monthly_tyres': []
    }

    for i in range(len(data_api)):
        for j in range(len(data_api[i])):
            current_item = data_api[i][j]
            
            selection['loueur'].append(return_nan(current_item['loueur']))

            if current_item['variant'] is not None:
                selection['vehicle_variant_car_type'].append(return_nan(current_item['variant']['vehicle_variant_car_type']))
                selection['vehicle_variant_segment'].append(return_nan(current_item['variant']['vehicle_variant_segment']))
                selection['vehicle_variant_motorization_id'].append(return_nan(current_item['variant']['vehicle_variant_motorization_id']))
                selection['brand_name'].append(return_nan(current_item['variant']['brand_name']))
                selection['vehicle_variant_price_without_tax'].append(return_nan(current_item['variant']['vehicle_variant_price_without_tax']))
                selection['vehicle_variant_CV_horsepower'].append(return_nan(current_item['variant']['vehicle_variant_CV_horsepower']))
                selection['vehicle_variant_co2_emissions'].append(return_nan(current_item['variant']['vehicle_variant_co2_emissions']))
                selection['vehicle_variant_power'].append(return_nan(current_item['variant']['vehicle_variant_power']))
                selection['vehicle_variant_transmission'].append(return_nan(current_item['variant']['vehicle_variant_transmission']))
                selection['vehicle_variant_lenght'].append(return_nan(current_item['variant']['vehicle_variant_lenght']))
                selection['vehicle_variant_width'].append(return_nan(current_item['variant']['vehicle_variant_width']))
                selection['vehicle_variant_height'].append(return_nan(current_item['variant']['vehicle_variant_height']))
                selection['vehicle_variant_number_of_seats'].append(return_nan(current_item['variant']['vehicle_variant_number_of_seats']))
                selection['empty_weight_value'].append(return_nan(current_item['variant']['empty_weight_value']))
            else:
                selection['vehicle_variant_car_type'].append(np.nan)
                selection['vehicle_variant_segment'].append(np.nan)
                selection['vehicle_variant_motorization_id'].append(np.nan)
                selection['brand_name'].append(np.nan)
                selection['vehicle_variant_price_without_tax'].append(np.nan)
                selection['vehicle_variant_CV_horsepower'].append(np.nan)
                selection['vehicle_variant_co2_emissions'].append(np.nan)
                selection['vehicle_variant_power'].append(np.nan)
                selection['vehicle_variant_transmission'].append(np.nan)
                selection['vehicle_variant_lenght'].append(np.nan)
                selection['vehicle_variant_width'].append(np.nan)
                selection['vehicle_variant_height'].append(np.nan)
                selection['vehicle_variant_number_of_seats'].append(np.nan)
                selection['empty_weight_value'].append(np.nan)

            if current_item['matrix_driving_law'] is not None:
                selection['contract_duration'].append(return_nan(current_item['matrix_driving_law']['contract_duration']))
                selection['distance_km'].append(return_nan(current_item['matrix_driving_law']['distance_km']))
                selection['financial_rent'].append(return_nan(current_item['matrix_driving_law']['financial_rent']))
                selection['monthly_maintenance'].append(return_nan(current_item['matrix_driving_law']['monthly_maintenance']))
                selection['monthly_tyres'].append(return_nan(current_item['matrix_driving_law']['monthly_tyres']))
            else:
                selection['contract_duration'].append(np.nan)
                selection['distance_km'].append(np.nan)
                selection['financial_rent'].append(np.nan)
                selection['monthly_maintenance'].append(np.nan)
                selection['monthly_tyres'].append(np.nan)

    return selection


def save_to_csv(data, output_path):
    """
    Save extracted data to CSV file.

    Args:
        data (dict): Dictionary containing extracted data
        output_path (str): Path where CSV file will be saved
    """
    df_data = pd.DataFrame(data)

    df_data['financial_rent'] = (
        df_data['financial_rent']
        .astype(str).str.strip()                 # trim spaces
        .str.replace('\xa0', '', regex=False)    # remove NBSP if present
        .str.replace(' ', '', regex=False)       # remove thin spaces as thousands sep
        .str.replace(',', '.', regex=False)      # comma → dot
        .astype(float)
    )
    
    df_data['monthly_maintenance'] = (
        df_data['monthly_maintenance']
        .astype(str).str.strip()                 # trim spaces
        .str.replace('\xa0', '', regex=False)    # remove NBSP if present
        .str.replace(' ', '', regex=False)       # remove thin spaces as thousands sep
        .str.replace(',', '.', regex=False)      # comma → dot
        .astype(float)
    )

    df_data['monthly_tyres'] = (
        df_data['monthly_tyres']
        .astype(str).str.strip()                 # trim spaces
        .str.replace('\xa0', '', regex=False)    # remove NBSP if present
        .str.replace(' ', '', regex=False)       # remove thin spaces as thousands sep
        .str.replace(',', '.', regex=False)      # comma → dot
        .astype(float)
    )

    try:
        df_data.to_csv(output_path, index=False)
        logging.info(f"Data successfully saved to {output_path}")
    except PermissionError:
        logging.error(f"Error: Permission denied when writing to {output_path}")
        sys.exit(1)
    except Exception as e:
        logging.error(f"Error saving CSV file: {e}")
        sys.exit(1)


def main():
    """Main function to orchestrate the data extraction process."""
    # Load the JSON data from file
    data_api = load_json_data(DATA_API_PATH)
    
    # Extract data from JSON
    selection = extract_vehicle_data(data_api)
    
    # Save to CSV
    output_path = DATA_MATRICES_PATH
    save_to_csv(selection, output_path)

if __name__ == "__main__":
    # load_data_api()
    main()