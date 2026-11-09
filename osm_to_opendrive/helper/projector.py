import pyproj


class Projector:
    def __init__(self, lat_offset, lon_offset):
        zone = int((lon_offset + 180) / 6) + 1
        self.proj_str = f"+proj=utm +zone={zone} +ellps=WGS84 +datum=WGS84 +units=m +no_defs"
        if lat_offset < 0:
            self.proj_str += " +south"
        self.proj_str += f" +lat_0={lat_offset} +lon_0={lon_offset}"
        crs_from = pyproj.CRS.from_epsg(4326)
        crs_to = pyproj.CRS.from_proj4(self.proj_str)
        self.transformer = pyproj.Transformer.from_crs(crs_from, crs_to, always_xy=True)
        self.inverse_transformer = pyproj.Transformer.from_crs(crs_to, crs_from, always_xy=True)
        self.x_offset, self.y_offset = self.transformer.transform(lon_offset, lat_offset)

    def project(self, lat, lon):
        x_utm, y_utm = self.transformer.transform(lon, lat)
        return x_utm - self.x_offset, y_utm - self.y_offset

    def unproject(self, x, y):
        lon, lat = self.inverse_transformer.transform(x + self.x_offset, y + self.y_offset)
        return lat, lon
