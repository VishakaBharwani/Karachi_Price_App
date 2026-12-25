import { useState, useEffect, useCallback } from "react";
import { RefreshCw, AlertCircle } from "lucide-react";
import Navbar from "./components/Navbar";
import Hero from "./components/Hero";
import PredictForm from "./components/PredictForm";
import ResultCard from "./components/ResultCard";
import CategoryCards from "./components/CategoryCards";
import FeaturedCard from "./components/FeaturedCard";
import InsightsPanel from "./components/InsightsPanel";
import AreaGuide from "./components/AreaGuide";
import Footer from "./components/Footer";
import About from "./pages/About";
import Contact from "./pages/Contact";

const getPage = () => {
  const name = window.location.hash.replace("#", "");
  return ["areas", "about", "contact"].includes(name) ? name : "home";
};
import {
  fetchLocations,
  fetchStats,
  fetchFeatured,
  fetchMatches,
  predictProperty,
} from "./api";

export default function App() {
  const [page, setPage] = useState(getPage);

  useEffect(() => {
    const onHashChange = () => {
      setPage(getPage());
      window.scrollTo({ top: 0, behavior: "instant" });
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  // Data fetched from Flask API
  const [locations, setLocations] = useState([]);
  const [locationsLoading, setLocationsLoading] = useState(true);
  const [stats, setStats] = useState(null);
  const [statsLoading, setStatsLoading] = useState(true);
  const [featured, setFeatured] = useState([]);
  const [featuredLoading, setFeaturedLoading] = useState(true);
  const [apiBannerError, setApiBannerError] = useState("");

  // Prediction form state
  const [formValues, setFormValues] = useState({
    location: "DHA Defence",
    propertyType: "House",
    areaValue: "2178",
    areaUnit: "sqft",
    bedrooms: 4,
    baths: 4,
  });
  const [highlightPulse, setHighlightPulse] = useState(false);

  // Prediction result state
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [lastQuery, setLastQuery] = useState(null);
  const [matches, setMatches] = useState(null);
  const [comparedListingPrice, setComparedListingPrice] = useState(null);

  const loadFeatured = useCallback(async (typeFilter = "") => {
    setFeaturedLoading(true);
    try {
      const data = await fetchFeatured(typeFilter);
      setFeatured(Array.isArray(data) ? data : []);
    } catch (err) {
      setApiBannerError(err.message);
    } finally {
      setFeaturedLoading(false);
    }
  }, []);

  // Load initial API data on mount
  useEffect(() => {
    let active = true;

    async function bootstrap() {
      setApiBannerError("");

      try {
        const [locsData, statsData, featData] = await Promise.all([
          fetchLocations(),
          fetchStats(),
          fetchFeatured(),
        ]);

        if (!active) return;

        if (Array.isArray(locsData)) {
          setLocations(locsData);
          // Ensure default location exists in loaded list
          if (locsData.length > 0 && !locsData.includes("DHA Defence")) {
            setFormValues((prev) => ({ ...prev, location: locsData[0] }));
          }
        }
        setStats(statsData);
        setFeatured(Array.isArray(featData) ? featData : []);
      } catch (err) {
        if (active) setApiBannerError(err.message);
      } finally {
        if (active) {
          setLocationsLoading(false);
          setStatsLoading(false);
          setFeaturedLoading(false);
        }
      }
    }

    bootstrap();
    return () => {
      active = false;
    };
  }, []);

  const triggerHighlight = () => {
    setHighlightPulse(true);
    window.setTimeout(() => setHighlightPulse(false), 1200);
  };

  const scrollToPredictForm = () => {
    const el = document.getElementById("predict-section");
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  // Run POST /api/predict
  const handlePredict = async (payload, originalListedPrice = null) => {
    setPredicting(true);
    setPredictError("");
    setLastQuery(payload);
    setComparedListingPrice(originalListedPrice);
    setMatches(null);

    try {
      const res = await predictProperty(payload);
      setPrediction(res);
      fetchMatches(payload)
        .then(setMatches)
        .catch(() => setMatches({ listings: [], exact_count: 0 }));
    } catch (err) {
      setPrediction(null);
      setPredictError(err.message || "Unable to complete prediction.");
    } finally {
      setPredicting(false);
    }
  };

  // Clicking "Houses" or "Flats" category card pre-selects that property type
  const handleSelectCategory = (type) => {
    setFormValues((prev) => ({ ...prev, propertyType: type }));
    scrollToPredictForm();
    triggerHighlight();
  };

  // Clicking "Predict this" on a Featured Property card fills the form & predicts
  const handlePredictFeatured = (listing) => {
    const nextValues = {
      location: listing.location,
      propertyType: listing.type,
      areaValue: String(Math.round(listing.area_sqft)),
      areaUnit: "sqft",
      bedrooms: listing.bedrooms,
      baths: listing.baths,
    };
    setFormValues(nextValues);
    scrollToPredictForm();
    triggerHighlight();
    handlePredict(
      {
        location: listing.location,
        property_type: listing.type,
        area_sqft: Number(listing.area_sqft),
        bedrooms: Number(listing.bedrooms),
        baths: Number(listing.baths),
      },
      listing.listed_price
    );
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F4F7FC]">
      {/* A) Sticky Deep Navy Navbar */}
      <Navbar activeSection={page} />

      <main className="flex-1">
        {page === "areas" && <AreaGuide />}
        {page === "about" && <About />}
        {page === "contact" && <Contact />}
        {page === "home" && (
        <>
        {/* B) Hero Banner with Mazar-e-Quaid & Navy Gradient Overlay */}
        <Hero />

        {/* C) Overlapping White Prediction Card */}
        <PredictForm
          locations={locations}
          locationsLoading={locationsLoading}
          formValues={formValues}
          onChange={setFormValues}
          onSubmit={(payload) => handlePredict(payload, null)}
          isSubmitting={predicting}
          highlightPulse={highlightPulse}
        />

        {/* Friendly API connection banner if backend is unreachable */}
        {apiBannerError && (
          <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-4">
            <div className="bg-amber-50 border border-amber-200 rounded-xl px-4 py-3 text-xs sm:text-sm text-amber-900 flex items-center gap-2.5 shadow-sm">
              <AlertCircle className="w-4 h-4 text-amber-600 flex-shrink-0" />
              <span>{apiBannerError}</span>
            </div>
          </div>
        )}

        {/* D) Animated Prediction Result Panel */}
        <ResultCard
          loading={predicting}
          error={predictError}
          result={prediction}
          lastQuery={lastQuery}
          comparedListingPrice={comparedListingPrice}
          segmentRanges={stats?.segment_ranges || null}
        />

        {prediction && matches && (
          <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-10">
            <h2 className="text-xl sm:text-2xl font-extrabold text-navy-900">
              {matches.listings.length === 0
                ? "No similar listings found"
                : matches.exact_count > 0
                ? `Listings in ${lastQuery.location} with ${lastQuery.bedrooms} bedrooms`
                : `Closest listings in ${lastQuery.location}`}
            </h2>
            {matches.listings.length === 0 ? (
              <p className="mt-2 text-sm text-slate-500">
                There are no similar {lastQuery.property_type.toLowerCase()}s in {lastQuery.location} in our data.
                Try another bedroom count or area.
              </p>
            ) : (
              <div className="mt-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                {matches.listings.map((listing, idx) => (
                  <FeaturedCard
                    key={`${listing.area_sqft}-${listing.listed_price}-${idx}`}
                    listing={listing}
                    index={idx}
                    onPredictThis={handlePredictFeatured}
                  />
                ))}
              </div>
            )}
          </section>
        )}

        {/* E) Category Cards: Houses & Flats */}
        <CategoryCards
          selectedType={formValues.propertyType}
          onSelectType={handleSelectCategory}
          houseCount={stats?.house_count}
          flatCount={stats?.flat_count}
        />

        {/* F) Featured Properties (Left) + G) Karachi Property Insights Panel (Right) */}
        <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-10 sm:mt-12">
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
            {/* Featured Properties Column */}
            <div className="xl:col-span-8 flex flex-col">
              <div className="flex items-center justify-between flex-wrap gap-3 mb-4">
                <div className="flex items-center gap-2.5">
                  <span className="w-1.5 h-7 rounded-full bg-navy-900" />
                  <h2 className="text-xl sm:text-2xl font-extrabold text-navy-900">
                    Featured Properties
                  </h2>
                </div>

                <button
                  type="button"
                  onClick={() => loadFeatured()}
                  disabled={featuredLoading}
                  className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-gold-500 hover:bg-gold-600 disabled:opacity-60 text-navy-950 text-xs sm:text-sm font-bold shadow-sm transition-colors"
                >
                  <RefreshCw
                    className={`w-3.5 h-3.5 ${featuredLoading ? "animate-spin" : ""}`}
                  />
                  <span>Refresh Listings</span>
                </button>
              </div>

              {featuredLoading && featured.length === 0 ? (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4 flex-1">
                  {[0, 1, 2].map((skeleton) => (
                    <div
                      key={skeleton}
                      className="bg-white rounded-2xl border border-slate-200/80 shadow-card overflow-hidden animate-pulse"
                    >
                      <div className="h-44 bg-slate-200" />
                      <div className="p-4 space-y-3">
                        <div className="h-4 bg-slate-200 rounded w-3/4" />
                        <div className="h-3 bg-slate-100 rounded w-1/2" />
                        <div className="h-8 bg-slate-100 rounded-xl w-full mt-4" />
                      </div>
                    </div>
                  ))}
                </div>
              ) : featured.length === 0 ? (
                <div className="bg-white rounded-2xl border border-slate-200 p-8 text-center text-sm text-slate-500 flex-1 flex items-center justify-center">
                  Listings are not available right now. Please try again later.
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4 flex-1">
                  {featured.map((listing, idx) => (
                    <FeaturedCard
                      key={`${listing.location}-${listing.area_sqft}-${listing.listed_price}-${idx}`}
                      listing={listing}
                      index={idx}
                      onPredictThis={handlePredictFeatured}
                    />
                  ))}
                </div>
              )}
            </div>

            {/* Insights Panel Sidebar */}
            <div className="xl:col-span-4">
              <InsightsPanel stats={stats} loading={statsLoading} />
            </div>
          </div>
        </section>
        </>
        )}
      </main>

      {/* I) Footer & Contact */}
      <Footer />
    </div>
  );
}
