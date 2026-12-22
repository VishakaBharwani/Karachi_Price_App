const AREAS = [
  ["DHA Defence", "10.25 crore", "1.25 crore"],
  ["Bahria Town Karachi", "1.40 crore", "71.5 lakh"],
  ["Gulistan-e-Jauhar", "3 crore", "72 lakh"],
  ["Gulshan-e-Iqbal", "4.25 crore", "90 lakh"],
  ["North Nazimabad", "4 crore", "70 lakh"],
  ["Scheme 33", "1.70 crore", "60 lakh"],
  ["North Karachi", "1.49 crore", "38 lakh"],
  ["Gadap Town", "90 lakh", "33 lakh"],
];

export default function AreaGuide() {
  return (
    <section className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-14">
      <h2 className="text-2xl font-extrabold text-navy-900">What homes cost, area by area</h2>
      <p className="mt-1 text-sm text-slate-600 max-w-2xl">
        Typical (median) asking prices from 2018–19 sale listings. Today's prices may be very different.
      </p>
      <div className="mt-5 overflow-x-auto bg-white rounded-2xl border border-slate-200 shadow-card">
        <table className="w-full text-sm text-left">
          <thead className="bg-navy-900 text-white">
            <tr>
              <th className="px-4 py-3">Area</th>
              <th className="px-4 py-3">House</th>
              <th className="px-4 py-3">Flat</th>
            </tr>
          </thead>
          <tbody>
            {AREAS.map(([area, house, flat]) => (
              <tr key={area} className="border-t border-slate-100">
                <th className="px-4 py-3 font-semibold text-navy-900">{area}</th>
                <td className="px-4 py-3">PKR {house}</td>
                <td className="px-4 py-3">PKR {flat}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
