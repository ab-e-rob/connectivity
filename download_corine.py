import jwt  # PyJWT library
import requests
import time
import json

# Load saved key from filesystem
service_key = json.load(open('corine_credentials.json', 'rb'))

private_key = service_key['private_key'].encode('utf-8')

# Create the claim set (JWT payload)
claim_set = {
    "iss": service_key['client_id'],
    "sub": service_key['user_id'],
    "aud": service_key['token_uri'],
    "iat": int(time.time()),
    "exp": int(time.time() + (60 * 60)),  # Token valid for 1 hour
}

# Generate JWT token
grant = jwt.encode(claim_set, private_key, algorithm='RS256')

# Get OAuth2 access token
token_url = service_key['token_uri']
response = requests.post(
    token_url,
    data={
        "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
        "assertion": grant
    },
    headers={"Content-Type": "application/x-www-form-urlencoded"}
)

if response.status_code == 200:
    access_token = response.json()['access_token']
    print("✅ Token obtained successfully!")
else:
    print("❌ Failed to obtain token:", response.text)
    exit()

# Prepare the data request to order the prepackaged dataset
url = 'https://clms-prod.eea.europa.eu/api/'

response = requests.post(
    url,
    headers={
        'Accept': 'application/json',
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {access_token}'
    },
    json={
        'Datasets': [
            {
                'DatasetID': '0407d497d3c44bcd93ce8fd5bf78596a',
                'FileID': '1bda2fbd-3230-42ba-98cf-69c96ac063bc'  # VECTOR (GDB)
            },
            {
                'DatasetID': '0407d497d3c44bcd93ce8fd5bf78596a',
                'FileID': '7bcdf9d1-6ba0-4d4e-afa8-01451c7316cb'  # RASTER (GeoTIFF)
            }
        ]
    }
)

if response.status_code == 200:
    print("✅ Dataset order placed successfully!")
else:
    print("❌ Failed to place dataset order:", response.json())