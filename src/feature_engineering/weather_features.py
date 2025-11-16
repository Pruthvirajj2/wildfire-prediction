"""
Weather and Climate Features Module
Calculate drought indices, weather features, and fire weather indices
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict
import warnings
warnings.filterwarnings('ignore')


class DroughtIndices:
    """Calculate drought and moisture indices"""

    @staticmethod
    def calculate_spi(
        precipitation: np.ndarray,
        window: int = 30
    ) -> np.ndarray:
        """
        Calculate Standardized Precipitation Index (SPI)

        Args:
            precipitation: Daily precipitation values
            window: Time window in days

        Returns:
            SPI values
        """
        # Calculate rolling sum
        precip_sum = pd.Series(precipitation).rolling(window=window, min_periods=1).sum()

        # Standardize
        spi = (precip_sum - precip_sum.mean()) / precip_sum.std()

        return spi.values

    @staticmethod
    def calculate_kbdi(
        temp_max: np.ndarray,
        precipitation: np.ndarray,
        annual_precip: float = 800
    ) -> np.ndarray:
        """
        Calculate Keetch-Byram Drought Index (KBDI)
        Measures soil moisture deficit

        Args:
            temp_max: Maximum daily temperature (Celsius)
            precipitation: Daily precipitation (mm)
            annual_precip: Mean annual precipitation (mm)

        Returns:
            KBDI values (0-200)
        """
        kbdi = np.zeros(len(temp_max))

        for i in range(1, len(temp_max)):
            # Precipitation reduction
            precip_reduction = min(precipitation[i], 5.0)

            # Drought factor
            drought_factor = (203.2 - kbdi[i-1]) * (
                0.968 * np.exp(0.0486 * temp_max[i]) - 8.30
            ) * 0.001

            # Net KBDI
            if annual_precip > 0:
                drought_factor = drought_factor * (1 + (10.88 * np.exp(-annual_precip / 305)))

            kbdi[i] = max(0, min(200, kbdi[i-1] + drought_factor - precip_reduction))

        return kbdi

    @staticmethod
    def calculate_vpd(
        temp: np.ndarray,
        relative_humidity: np.ndarray
    ) -> np.ndarray:
        """
        Calculate Vapor Pressure Deficit (VPD)
        Indicates atmospheric drying power

        Args:
            temp: Temperature (Celsius)
            relative_humidity: Relative humidity (%)

        Returns:
            VPD in kPa
        """
        # Saturation vapor pressure (kPa)
        svp = 0.6108 * np.exp((17.27 * temp) / (temp + 237.3))

        # Actual vapor pressure
        avp = svp * (relative_humidity / 100.0)

        # VPD
        vpd = svp - avp

        return vpd

    @staticmethod
    def calculate_emc(
        temp: np.ndarray,
        relative_humidity: np.ndarray
    ) -> np.ndarray:
        """
        Calculate Equilibrium Moisture Content (EMC)
        Indicates fuel moisture content

        Args:
            temp: Temperature (Celsius)
            relative_humidity: Relative humidity (%)

        Returns:
            EMC percentage
        """
        # Convert RH to decimal
        rh_decimal = relative_humidity / 100.0

        # Calculate EMC using Nelson's equation
        with np.errstate(divide='ignore', invalid='ignore'):
            emc = 1800 / 273.15 * (
                0.626 + 0.000938 * rh_decimal + 0.000303 * temp
            ) * rh_decimal

        emc = np.where(np.isfinite(emc), emc, 0)
        emc = np.clip(emc, 0, 30)

        return emc


class FireWeatherIndices:
    """Calculate fire weather indices"""

    @staticmethod
    def calculate_fwi_components(
        temp: float,
        rh: float,
        wind: float,
        rain: float,
        ffmc_prev: float = 85.0,
        dmc_prev: float = 6.0,
        dc_prev: float = 15.0,
        month: int = 6
    ) -> Dict[str, float]:
        """
        Calculate Canadian Forest Fire Weather Index (FWI) System components

        Args:
            temp: Temperature (Celsius)
            rh: Relative humidity (%)
            wind: Wind speed (km/h)
            rain: 24-hour rainfall (mm)
            ffmc_prev: Previous FFMC value
            dmc_prev: Previous DMC value
            dc_prev: Previous DC value
            month: Month (1-12)

        Returns:
            Dictionary with FWI components
        """
        # Fine Fuel Moisture Code (FFMC)
        mo = 147.2 * (101 - ffmc_prev) / (59.5 + ffmc_prev)

        if rain > 0.5:
            rf = rain - 0.5
            if mo <= 150:
                mo = mo + 42.5 * rf * np.exp(-100 / (251 - mo)) * (1 - np.exp(-6.93 / rf))
            else:
                mo = mo + 42.5 * rf * np.exp(-100 / (251 - mo)) * (1 - np.exp(-6.93 / rf)) + \
                     0.0015 * (mo - 150)**2 * np.sqrt(rf)

        ed = 0.942 * (rh**0.679) + 11 * np.exp((rh - 100) / 10) + \
             0.18 * (21.1 - temp) * (1 - np.exp(-0.115 * rh))

        if mo < ed:
            ew = 0.618 * (rh**0.753) + 10 * np.exp((rh - 100) / 10) + \
                 0.18 * (21.1 - temp) * (1 - np.exp(-0.115 * rh))
            if mo <= ew:
                kl = 0.424 * (1 - ((100 - rh) / 100)**1.7) + \
                     0.0694 * np.sqrt(wind) * (1 - ((100 - rh) / 100)**8)
                kw = kl * (0.581 * np.exp(0.0365 * temp))
                m = ew - (ew - mo) * (10**(-kw))
            else:
                m = mo
        else:
            m = mo

        ffmc = 59.5 * (250 - m) / (147.2 + m)
        ffmc = max(0, min(101, ffmc))

        # Duff Moisture Code (DMC)
        day_length = [6.5, 7.5, 9.0, 12.8, 13.9, 13.9, 12.4, 10.9, 9.4, 8.0, 7.0, 6.0]
        Le = day_length[month - 1] if 1 <= month <= 12 else 9.0

        if rain > 1.5:
            re = 0.92 * rain - 1.27
            Mo = 20 + np.exp(5.6348 - dmc_prev / 43.43)
            b = 100 / (0.5 + 0.3 * dmc_prev) if dmc_prev <= 33 else \
                14 - 1.3 * np.log(dmc_prev) if dmc_prev <= 65 else \
                6.2 * np.log(dmc_prev) - 17.2
            Mr = Mo + 1000 * re / (48.77 + b * re)
            Pr = 244.72 - 43.43 * np.log(Mr - 20)
            dmc = max(0, Pr if Pr > 0 else dmc_prev)
        else:
            dmc = dmc_prev

        if temp > -1.1:
            K = 1.894 * (temp + 1.1) * (100 - rh) * Le * 0.0001
            dmc = dmc + 100 * K

        # Drought Code (DC)
        if rain > 2.8:
            rd = 0.83 * rain - 1.27
            Qo = 800 * np.exp(-dc_prev / 400)
            Qr = Qo + 3.937 * rd
            Dr = 400 * np.log(800 / Qr)
            dc = max(0, Dr if Dr > 0 else dc_prev)
        else:
            dc = dc_prev

        Lf = [-1.6, -1.6, -1.6, 0.9, 3.8, 5.8, 6.4, 5.0, 2.4, 0.4, -1.6, -1.6]
        Lf_val = Lf[month - 1] if 1 <= month <= 12 else 1.4

        if temp > -2.8:
            V = 0.36 * (temp + 2.8) + Lf_val
            dc = dc + 0.5 * V if V > 0 else dc

        # Initial Spread Index (ISI)
        fw = np.exp(0.05039 * wind)
        m = 147.2 * (101 - ffmc) / (59.5 + ffmc)
        ff = 19.115 * np.exp(-0.1386 * m) * (1 + m**5.31 / 4.93e7)
        isi = 0.208 * fw * ff

        # Build Up Index (BUI)
        if dmc <= 0.4 * dc:
            bui = 0.8 * dmc * dc / (dmc + 0.4 * dc)
        else:
            bui = dmc - (1 - 0.8 * dc / (dmc + 0.4 * dc)) * \
                  (0.92 + (0.0114 * dmc)**1.7)

        bui = max(0, bui)

        # Fire Weather Index (FWI)
        if bui <= 80:
            fD = 0.626 * bui**0.809 + 2
        else:
            fD = 1000 / (25 + 108.64 * np.exp(-0.023 * bui))

        B = 0.1 * isi * fD
        if B > 1:
            fwi = np.exp(2.72 * (0.434 * np.log(B))**0.647)
        else:
            fwi = B

        return {
            'ffmc': round(ffmc, 1),
            'dmc': round(dmc, 1),
            'dc': round(dc, 1),
            'isi': round(isi, 1),
            'bui': round(bui, 1),
            'fwi': round(fwi, 1)
        }

    @staticmethod
    def calculate_fosberg_index(
        temp: float,
        rh: float,
        wind: float
    ) -> float:
        """
        Calculate Fosberg Fire Weather Index

        Args:
            temp: Temperature (Celsius)
            rh: Relative humidity (%)
            wind: Wind speed (km/h)

        Returns:
            Fosberg index value
        """
        # Convert wind to mph
        wind_mph = wind * 0.621371

        # Calculate EMC
        if rh < 10:
            emc = 0.03 + 0.2626 * rh - 0.00104 * rh * temp
        elif rh < 50:
            emc = 2.22 - 0.160 * rh + 0.00145 * rh * temp
        else:
            emc = 21.06 - 0.4944 * rh + 0.005565 * rh**2 - \
                  0.00063 * rh * temp

        emc = max(1, min(30, emc))

        # Calculate moisture damping coefficient
        eta_m = 1 - 2 * (emc / 30) + 1.5 * (emc / 30)**2 - 0.5 * (emc / 30)**3

        # Calculate wind function
        eta_w = (wind_mph**0.5) / 1.77

        # Fosberg Index
        fosberg = eta_m * eta_w

        return round(fosberg, 1)


class WeatherFeatureEngineer:
    """Engineer weather-related features for fire prediction"""

    def __init__(self):
        self.drought = DroughtIndices()
        self.fire_weather = FireWeatherIndices()

    def add_weather_features(
        self,
        df: pd.DataFrame,
        temp_col: str = 'temperature',
        rh_col: str = 'relative_humidity',
        wind_col: str = 'wind_speed',
        precip_col: str = 'precipitation'
    ) -> pd.DataFrame:
        """
        Add comprehensive weather features

        Args:
            df: DataFrame with weather data
            temp_col: Temperature column name
            rh_col: Relative humidity column name
            wind_col: Wind speed column name
            precip_col: Precipitation column name

        Returns:
            DataFrame with added features
        """
        df = df.copy()

        # VPD
        df['vpd'] = self.drought.calculate_vpd(
            df[temp_col].values,
            df[rh_col].values
        )

        # EMC
        df['emc'] = self.drought.calculate_emc(
            df[temp_col].values,
            df[rh_col].values
        )

        # SPI
        if precip_col in df.columns:
            df['spi_30d'] = self.drought.calculate_spi(
                df[precip_col].values,
                window=30
            )

        # Rolling statistics
        for col in [temp_col, rh_col, wind_col]:
            if col in df.columns:
                df[f'{col}_7d_mean'] = df[col].rolling(7, min_periods=1).mean()
                df[f'{col}_7d_max'] = df[col].rolling(7, min_periods=1).max()
                df[f'{col}_30d_mean'] = df[col].rolling(30, min_periods=1).mean()

        # Days since rain
        if precip_col in df.columns:
            rain_days = (df[precip_col] > 1.0).astype(int)
            df['days_since_rain'] = rain_days.groupby(
                rain_days.cumsum()
            ).cumcount()

        return df


def demo_fire_weather_calculation():
    """Demonstrate fire weather index calculation"""

    # Sample weather data
    temp = 25  # Celsius
    rh = 40  # %
    wind = 20  # km/h
    rain = 0  # mm

    fire_weather = FireWeatherIndices()

    # Calculate FWI components
    fwi_components = fire_weather.calculate_fwi_components(
        temp=temp,
        rh=rh,
        wind=wind,
        rain=rain,
        month=7
    )

    print("Fire Weather Index Components:")
    for key, value in fwi_components.items():
        print(f"  {key.upper()}: {value}")

    # Calculate Fosberg Index
    fosberg = fire_weather.calculate_fosberg_index(temp, rh, wind)
    print(f"\nFosberg Fire Weather Index: {fosberg}")


if __name__ == "__main__":
    demo_fire_weather_calculation()
