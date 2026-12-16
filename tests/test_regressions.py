from core import parse_filters, load_ontology, filter_products

def test_impossible_exact_power():
    _, products, _ = load_ontology()
    filters = parse_filters('Nájdi cigaretu s výkonom 999 W do 10 eur')
    assert filters['min_power'] == filters['max_power'] == 999
    assert filter_products(products, filters)[0] == []

def test_accessory_with_device_name():
    assert parse_filters('náhradný pod pre VapeGear Flow do 10 eur')['category'] == 'Prislusenstvo_k_cigaretam'
