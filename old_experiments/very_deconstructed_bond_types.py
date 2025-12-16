#This file was an experiment in using extremely fine grained structured output and building up a bond piece by piece. Performance was quite low across LLMs.
#The LLMs had trouble keeping the structure in mind at the same time as the content.

from pydantic.v1 import BaseModel, Field, validator
from typing import List, Literal, Optional
from datetime import date
import re
from typing import Callable
import warnings


class UnstructuredBondInformationWithCitation(BaseModel):
    """
    Represents information about a single municipal bond issue/release that can be extracted from an official statement. It includes the summary information and the citation to the exact location (or locations)
    in the official documents where the information about the bond can be found. It is very important that this information is only about a SINGLE bond issue, not many bond issues.
    """

    unstructured_bond_summary_information: List[str] = Field(
        description="A high level summary of the information for a single bond issue. This information should include, where possible," + 
          "the issue amount, the interest rate, the maturity date, the issuer, and the CUSIP. Information should be included only if it can be found in the official statement." + 
          "If the information is not available, the field should be left blank."
    )

    quotations: List[str] = Field(
        description="A list of the exact quotations in the official document where the information about the bond can be found. "
    )

class OfficialStatementUnstructuredSummary(BaseModel):
    """
    Represents information about all of the municipal bond issues that are described in the official statement. It is a list of UnstrcutredBondInformationWithCitation objects which include pairs
    of bond information and the citation to the exact location in the official document where the information can be found.
    """

    bond_information: List[UnstructuredBondInformationWithCitation] = Field(
        description="A list of all the bond issues described in the official statement."
    )

    # This is a list of all the bond issues described in the official statement. 
    # Each bond issue is represented as a UnstructuredBondInformationWithCitation object, which includes a high level summary of the bond information and the citation to the exact location in the official document where the information can be found.



class OfficialStatementBondInformation(BaseModel):
    """
    Represents information about a municipal bond that can be extracted from official statements.
    """

    incorporated_state_code: str = Field(
        description="The two character abbreviation for the state from which this bond was incorporated."
    )
    # series: List[DeconstructedBondSeriesInfo] = Field(
    #     description="A list of bond series described in the official statement."
    # )

    cusip_prefix_list: List[str] = Field(
        description="A list of all of the CUSIP prefixes found in the official statement. These are generally six characters long and is often in the header of a table. DO NOT GUESS. THE EXACT TEXT MUST BE IN THE DOCUMENT"
    )

    cusip_suffix_list: List[str] = Field(
        description="A list of all the CUSIP suffixes found in the official statement. These are generally three characters long and are often found in rows of a table under the CUSIP prefix heading and column. DO NOT GUESS. THE EXACT TEXT MUST BE IN THE DOCUMENT"
    )

    cusip_list: List[str] = Field(
        description="Not to be filled in by helpful assistants. Leave this field blank."
    )

class BondYieldInformation(BaseModel):
    original_yield: Optional[float] = Field(
        description="At time of issue, the price (or yield, often expressed as a percent) of the bond."
    )

class AccrualDateInformation(BaseModel):
    accrual_date: Optional[date] = Field(
        description="""The date at which the bond begins to accrue an interest repayment responsibility. 
        Generally the same as the dated_date. (TODO: Verify definition)"""
    )

class BondInterestRateInformation(BaseModel):
    interest_rate: Optional[float] = Field(
        description="The interest rate of the bond."
    )

class BondMaturityDateInformation(BaseModel):
    maturity_date: Optional[date] = Field(
        description="The date which the bond offering reaches maturity."
    )

# At least in some bonds, this is a calculated field not one that is declared in the Official Statement.
class BondMaturityAmountInformation(BaseModel):
    maturity_amount: Optional[float] = Field(
        description="""This is the total amount the investor receives when the bond reaches its maturity date. 
        It includes the principal amount plus any interest earned over the life of the bond. 
        It can be less than the original principal amount because of things like sinking funds which pay portions of the bond back before maturity (common with term bonds, the large bonds that come at the end of a series--let’s have a look at an example on a call.)"""
    )




VALID_MUNI_ISSUE_TYPES = [
    "Build America Bonds Direct Pay",
    "Build America Bonds Tax Credit",
    "New Clean Renewable Energy Bonds Tax Credit",
    "New Clean Renewable Energy Bonds Direct Pay",
    "Qualified Energy Conservation Bonds Tax Credit",
    "Qualified Energy Conservation Bonds Direct Pay",
    "Qualified School Construction Bonds Tax Credit",
    "Qualified School Construction Bonds Direct Pay",
    "Qualified Zone Academy Bonds Tax Credit",
    "Qualified Zone Academy Bonds Direct Pay",
    "Recovery Zone Econ Dev Build America Bonds Direct Pay",
    "Recovery Zone Facilities Bonds",
    "Tribal Economic Development Bonds",
    "Green Bonds",
    "Municipal Liquidity Facility",
    "Property Assessed Clean Energy",
]

VALID_INTEREST_PAYMENT_FREQUENCIES = [
    "Fixed Date",
    "Last Day of Month",
    "Unknown",
    "Semiannually",
    "Monthly",
    "Annually",
    "Weekly",
    "Quarterly",
    "Every 2 years",
    "Every 3 years",
    "Every 4 years",
    "Every 5 years",
    "Every 7 years",
    "Every 8 years",
    "Biweekly",
    "Changeable",
    "Daily",
    "Term mode",
    "Interest at maturity",
    "Bimonthly",
    "Every 13 weeks",
    "Irregular",
    "Every 28 days",
    "Every 35 days",
    "Every 26 weeks",
    "Not Applicable",
    "Tied to prime",
    "One time",
    "Every 10 years",
    "Frequency to be determined",
    "Mandatory put",
    "Every 52 weeks",
    "When interest adjusts-commercial paper",
    "Zero coupon",
    "Certain years only",
    "Under certain circumstances",
    "Every 15 years",
    "Custom",
    "Single Interest Payment",
]

#Gil's validator from https://github.com/Ficc-ai/ficc/blob/d52bf4079af8a7d4759c4d055be64dcf0fad9c11/app_engine/demo/server/modules/data_preparation_for_pricing.py#L204
def calculate_cusip_check_digit(cusip):
    '''Adds the check digit if an 8 digit CUSIP is priced.'''
    if len(cusip) == 9: return ''

    cusip = cusip.upper()
    total = 0

    for idx, char in enumerate(cusip):
        if idx >= 8: break

        if char.isdigit(): value = int(char)
        elif char.isalpha(): value = ord(char) - ord('A') + 10
        else: raise ValueError('Invalid character in CUSIP: ' + char)

        if idx % 2 == 1: value *= 2

        total += value // 10 + value % 10

    check_digit = (10 - (total % 10)) % 10
    return str(check_digit)    # this value is later appended to a string representation of CUSIP so we prefer `check_digit` to be in string form

class DeconstructedBondIssueInfo(BaseModel):
    """
    Represents information about an individual bond issue within a bond series.
    """

    cusip: str = Field(
        description="""A CUSIP number is a unique nine-digit identification number assigned to financial securities in the United States and Canada. 
        It covers equity, debt, derivatives, and other securities. CUSIP numbers are used to create a concrete distinction between securities that are traded on public markets. 
        In an official statement, the CUSIP for any particular issue will often be referred to only by its suffix to avoid repetition. 
        So, for example, if you had an official statement, it may say (or imply) that the overall CUSIP prefix is 112898, and that a particular issue as a suffix of BA8. 
        That makes the complete CUSIP for that issue 112898BA8."""
    )
    @validator('cusip')
    def validate_cusip(cls, v: str, values: dict, config: dict, field: Field) -> str:
        print("Validating CUSIP")
        if not re.match(r'^[0-9A-Z]{9}$', v):
            raise ValueError('CUSIP must be exactly 9 alphanumeric characters')

        # Get the calculate_cusip_check_digit function from the config
        calculate_check_digit: Callable[[str], str] = config.get('calculate_cusip_check_digit', calculate_cusip_check_digit)

        # Calculate the check digit
        first_eight = v[:8]
        calculated_check_digit = calculate_check_digit(first_eight)

        # Compare the calculated check digit with the provided one
        if calculated_check_digit != v[8]:
            raise ValueError(f'Invalid CUSIP check digit. Expected {calculated_check_digit}, but got {v[8]}')

        return v
    issue_amount: Optional[float] = Field(
        description="The value of the debt raised through this offering, in dollars."
    )
    is_callable: Optional[bool] = Field(
        description="""Callable or redeemable bonds are bonds that can be redeemed or paid off by the issuer prior to the bonds' maturity date. 
        When an issuer calls its bonds, it pays investors the call price (usually the face value of the bonds) together with accrued interest to date and, at that point, stops making interest payments."""
    )
    make_whole_call: Optional[bool] = Field(
        description="""A make-whole call provision is a type of call provision on a bond allowing the issuer to pay off the remaining debt early. 
        The issuer typically has to make a lump-sum payment to the investor. The payment is derived from a formula based on the net present value (NPV) of the scheduled coupon payments and 
        the principal the investor would have received. Can be True, False, or Null (if unknown)"""
    )
    extraordinary_make_whole_call: Optional[bool] = Field(
        description="""This is a make-whole call provision that only triggers under specific, predefined (and presumably extraordinary) circumstances. 
        Can be True, False, or Null (if unknown)"""
    )
    accrual_date: Optional[date] = Field(
        description="""The date at which the bond begins to accrue an interest repayment responsibility. 
        Generally the same as the dated_date. (TODO: Verify definition)"""
    )
    use_of_proceeds: Optional[Literal[
        "Unknown",
        "Single-family housing",
        "Multi-family housing",
        "Single/multi-family housing",
        "New public housing",
        "CMO-backed housing",
        "Senior housing independent living",
        "Student housing",
        "Other housing",
        "Primary/secondary education",
        "Higher education",
        "Student loans",
        "Libraries or museums",
        "Private higher education",
        "Public higher education",
        "Charter school",
        "Other education",
        "Government/public buildings",
        "Fire station/equipment",
        "Correction facilities/courts",
        "General purpose/public impt",
        "Police station/equipment",
        "Redevelopment/land clearance",
        "Land preservation",
        "Other public service",
        "Military housing",
        "Public human service provider",
        "Mobile Home",
        "Hospitals",
        "Hospital equipment loans",
        "Lifecare/retirement centers",
        "Nursing homes",
        "Other health care",
        "Industrial development",
        "Pollution control",
        "Solid waste/res recovery",
        "Economic development",
        "Office building/limited partnerships",
        "Malls/shopping centers",
        "Secured airlines",
        "Unsecured airlines",
        "Other industrial development",
        "Private human service provider",
        "Hotel",
        "Civic/convention centers",
        "Stadiums/sports complex",
        "Theaters",
        "Parks/zoos/beaches",
        "Other recreation",
        "Airports",
        "Seaports/marine terminals",
        "Streets/highways",
        "Bridges",
        "Tunnels",
        "Parking facilities",
        "Mass/rapid transit",
        "Toll road",
        "Other transportation",
        "Electric & public power",
        "Water & sewer",
        "Gas",
        "Telephone",
        "Sanitation",
        "Flood control/storm drain",
        "Combined utilities",
        "Water",
        "Other utilities",
        "Sewer",
        "Cogeneration",
        "Veterans",
        "Agriculture",
        "Irrigation",
        "Other Post Employee Benefits",
        "Pension Obligation",
    ]] = Field(description="Describes how the proceeds from the bond will be used. If the proceeds are to be used for a different purpose than one of the listed purposes, simply leave this field blank.")
    
    @validator('use_of_proceeds', pre=True)
    def set_unknown_if_not_in_literal(cls, v):
        if v not in cls.__fields__['use_of_proceeds'].type_.__args__:
            return "Unknown"
        return v
    
    capital_type: Optional[Literal[
        "Unknown",
        "Refunding",
        "Advanced refunding",
        "Advanced refunding/New financing",
        "Current refunding",
        "Current refunding/New financing",
        "New financing",
        "Cross-over refinancing",
        "Remarketing/Conversion",
        "Remarketed/Converted",
        "Restructured debt",
        "Muni forward",
        "Sale canceled",
        "Escrow receipt-Pur Muni forward",
        "Sale postponed",
        "Null value",
    ]] = Field(
        description="""This field clarifies whether this is a bond for new financing of a project or whether its purpose is one of several different types of capital/financial re-engineering."""
    )
    coupon_type: Optional[Literal[
        "Unknown",
        "Short term discount",
        "Fixed rate - unconfirmed",
        "Adjustable rate",
        "Zero coupon",
        "Floating rate",
        "Index Linked",
        "Stepped coupon",
        "Fixed rate",
        "Stripped convertible",
        "Deferred interest",
        "Floating rate @ floor",
        "Stripped tax credit",
        "Inverse floating",
        "Stripped coupon principal",
        "Linked inverse floater",
        "Flexible rate",
        "Original issue discount",
        "Stripped principal",
        "Reserve CUSIP",
        "Variable rate",
        "Stripped coupon",
        "Floating auction rate",
        "Tax credit",
        "Tax credit OID",
        "Stripped coupon payment",
        "Stepped up stepped down",
        "Credit Sensitive",
        "Pay in kind",
        "Range",
        "Digital",
        "Reset",
    ]] = Field(
        description="""Coupon_type is the category of bond repayment. The most typical kind of coupon payment is a fixed-rate coupon where a fixed interest rate is chosen at bond issuance and stays the same for the bond's duration."""
    )
    called_redemption_type: Optional[Literal[
        "Cash and Securities",
        "Cash",
        "Cash or Securities",
        "Index Linked",
        "Commodity Linked",
        "Equity Linked",
        "Currency Linked",
        "Securities",
    ]] = Field(
        description="""This field defines the possible ways that the bond may be redeemed (called) early.  
        The most common redemption type is Cash. Can be null."""
    )
    sink_frequency: Optional[Literal[
        "Unknown",
        "Annually",
        "Semiannually",
        "Quarterly",
        "Monthly",
    ]] = Field(
        description="""This field is only applicable for Sinkable bonds and is otherwise left null. A sinkable bond is backed by a fund that is used to repurchase a portion of the bind issue periodically. 
        This field represents the frequency of that repurchase."""
    )
    sink_amount_type: Optional[Literal[
        "Unknown",
        "Invested Sinking Fund",
        "Mandatory Sinking Fund",
        "No sinking fund",
        "Optional/anticipated sinking fund",
        "Super sinking fund",
        "Drawing and Purchase",
        "Amortising",
        "Property Addition",
        "Purchase Fund",
        "Accumulator",
        "Anticipated redemption",
        "Estimated redemption",
        "Installment payment",
    ]] = Field(
        description="""This field is a description of the type of Sinkable fund backing a sinkable bond. 
        Will be null if the bond is not sinkable. If the bond is sinkable,  possible values include:"""
    )
    par_price: Optional[float] = Field(
        description="""The par price (or par value or face value) represents the amount of money that the bond issuers agree to repay at the bond's maturity."""
    )
    par_call_date: Optional[date] = Field(
        description="""The call date is a day on which the issuer has the right to redeem a callable bond at par, or at a small premium to par, prior to the stated maturity date. 
        There can be multiple possible call dates for a bond. (TODO: Verify if par call date means )"""
    )
    call_timing: Optional[Literal[
        "Unknown",
        "Any Time",
        "On Payment Dates",
        "Monthly",
        "Not callable in-whole",
        "Specific Dates",
        "On record date",
        "Any interest adjustment date",
        "Quarterly",
        "Semi-annually",
        "Under Certain Circumstances",
        "Payable on Dividend Dates",
    ]] = Field(
        description="""This is a structured representation of when this bond is callable. Callable bonds are typically renewable at par value at a call date, which may be repeating.  
        This field describes the schedule or "timing" of those call dates."""
    )
    federal_tax_status: Optional[Literal[
        "Unknown", "Subject to AMT", "Tax-exempt", "Taxable"
    ]] = Field(
        description="Indicates whether this particular bond is taxable by the U.S. Federal government."
    )
    callable_at_cav: Optional[bool] = Field(
        description="""Indicates whether this bound is callable at its CAV (Compound Accreted Value). 
        Compound accreted value (CAV) is a measure of the value of a zero-coupon bond at a point in time prior to its maturity date. 
        The CAV is calculated by taking its original purchase price and adding the accrued interest previously earned by the bondholder."""
    )
    other_enhancement_type: Optional[Literal[
        "Unknown",
        "GIC with",
        "State guaranteed",
        "State qualified school aid (MI, NJ, PA Only)",
        "Certificate of Deposit-FDIC",
        "Certificate of Deposit-FSLIC",
        "Guaranteed by",
        "City or County Gtd",
        "Guaranteed by the U.S. government",
        "Loan purchase agreement",
        "Certificate of Deposit-FDIC & FSLIC",
        "Bankers Acceptance",
        "Collateralized purchase agreement",
        "Qualified municipal bonds",
        "Gtd: Nat Rural Utilities Co-op Fin Corp",
        "State pool inv fd gtd",
        "Reinsurance",
        "Parent CUSIP insured",
        "State school aid program",
        "Loans to lenders agreement",
        "Minn School Dist enh program",
        "Permanent school fund guaranteed (TX Only)",
        "Parent CUSIP Gtd",
        "Parent CUSIP enh by LOC",
        "Parent CUSIP partially refunded",
        "Prin/int paid by U.S. govs in escrow",
        "GTD Student loans",
        "Prin/int paid by oblig of Inter. Bk for Reconst & Dev",
        "Utah State School Ins",
        "Prepaid gas contract",
        "Prepaid electric contract",
        "Tobacco settlement",
        "Miss Adequate Educ program (MAEP)",
        "Collateralized",
        "ARKANSAS SCHOOL DISTRICT ENHANCEMENT PROGRAM",
        "CALIFORNIA INFRASTRUCTURE BK SCH AID INTERCEPT PG",
        "COLORADO SCHOOL DISTRICT ENHANCEMENT PROGRAM",
        "COLORADO HIGHER EDUCATION ENHANCEMENT PROGRAM",
        "GEORGIA SCHOOL DISTRICT INTERCEPT PROGRAM",
        "IDAHO SCHOOL BOND GUARANTY PROGRAM",
        "INDIANA SCHOOL DISTRICT ENHANCEMENT PROGRAM",
        "KENTUCKY PUBLIC UNIVERSITY INTERCEPT PROGRAM",
        "KENTUCKY SCHOOL DISTRICT ENHANCEMENT PROGRAM",
        "MASSACHUSETTS QUALIFIED BOND PROGRAM",
        "MARYLAND INFRASTRUCTURE FINANCING INTERCEPT PROG",
        "MICHIGAN SCHOOL BOND QUAL & LOAN PROG",
        "MINNESOTA CREDIT ENHANCEMENT PROGRAM",
        "MISSOURI DIRECT DEPOSIT AGREEMENT INTERCEPT PROG",
        "NORTH DAKOTA DEPT OF PUB INSTR SCH DIST CRED ENH",
        "NEW JERSEY SCHOOL BOND RESERVE ACT",
        "NEW JERSEY MUNICIPAL QUALIFIED BOND PROGRAM",
        "NEW MEXICO SCHOOL DISTRICT ENHANCEMENT PROGRAM",
        "NEVADA SCHOOL DISTRICT BOND GUARANTEE PROGRAM",
        "DASNY OMRDD INTERCEPT PROGRAM",
        "DASNY MASTER BOCES PROGRAM",
        "DASNY COURT FACILITIES PROGRAM",
        "DASNY MUNICIPAL HEALTH FACILITIES PROGRAM",
        "DASNY SCHOOL DISTRICT REVENUE BOND FINANCING PROG",
        "NEW YORK STATE SECTION 99 B INTERCEPT PROGRAM",
        "OHIO SCHOOL DISTRICT CREDIT ENHANCEMENT PROGRAM",
        "OHIO TECHNICAL AND COMMUNITY COLLEGE PROGRAM",
        "OREGON PENSION OBLIGATION STATE INTERCEPT PROGRAM",
        "PENNSYLVANIA ST PUB SCH BLDG AUTH LEASE INTERCEPT",
        "PENNSYLVANIA SCH DIST FISCAL AGENT AGRMT INTERCEPT",
        "PENNSYLVANIA ACT 150 SCH DIST INTERCEPT PROG",
        "RHODE ISLAND HLTH AND EDUC BLDG CORP INTERCEPT",
        "RHODE ISLAND HEBC 6 MONTH INTERCEPT PROGRAM",
        "SOUTH CAROLINA SCH DIST CREDIT ENHANCEMENT PROG",
        "TENNESSEE ST SCH BOARD AUTH HIGHER ED INTERCEPT",
        "TENNESSEE STATE SCH BOND AUTHORITY INTERCEPT PROG",
        "TEXAS HIGHER EDUCATION BOND PROGRAM",
        "VIRGINIA LOCALITIES INTERCEPT PROGRAM",
        "WEST VIRGINIA MUNICIPAL BOND COMMISSION PROGRAM",
        "WYOMING SCHOOL DISTRICT BOND GUARANTEE PROGRAM",
        "MICHIGAN STATE SCHOOL BOND LOAN FUND PROGRAM",
        "OREGON SCHOOL BOND GUARANTEE PROGRAM",
        "WASHINGTON SCHOOL BOND GUARANTY PROGRAM",
        "NEW JERSEY COUNTY COLLEGE ENHANCEMENT BOND PROGRAM",
        "ARKANSAS SCHOOL DISTRICT ENH PROGRAM (PRE-DEFAULT)",
        "IDAHO SALES TAX GUARANTY PROGRAM",
        "STATE OF OKLAHOMA CREDIT ENH RESERVE FD GUARANTEE",
        "Vermont State Aid Intercept Program",
        "SOUTH DAKOTA ST AID INTERCEPT PROG",
        "NEW JERSEY SCH DIST ENHANCEMENT PROG CHAPTER 72",
        "NEW JERSEY QUALIFIED SCHOOL BOND PROGRAM",
        "NEW JERSEY SCH DIST ENHANCEMENT PROG - CHAPTER 74",
        "OKLAHOMA SCH DIST BOND GUARANTEE PROGRAM",
        "SOUTH DAKOTA SCH DIST CAPITAL OUTLAY LEASE PROGRAM",
        "CALIFORNIA MOTOR VEHICLE LICENSE FEE PROG",
        "CALIFORNIA ST TEACHERS RETIREMENT SYS",
        "OHIO MARKET ACCESS PROGRAM",
        "ARIZONA PUBLIC SCHOOL CREDIT ENHANCEMENT PROGRAM",
        "MICHIGAN CNTYS DISTRIBUTABLE ST AID INTERCEPT PROG",
        "CITY OF DETROIT DISTRIBUTABLE ST AID INTERCEPT PG",
        "UTAH CHARTER SCHOOL CREDIT ENHANCEMENT PROGRAM",
        "OTHER ENH TYPE",
    ]] = Field(
        description="""This is an indication of what (if any) credit enhancement is associated with a particular bond. 
        These enhancements are strategies for improving the credit risk profile of a business, usually to obtain better terms for repaying debt (or a lower interest rate on the bond)."""
    )
    sp_long: Optional[str] = Field(
        description="The Standard & Poor Bond long-term rating for the associated bond."
    )
    sp_stand_alone: Optional[str] = Field(
        description="""This rating assesses the issuer's intrinsic creditworthiness without considering external support factors. 
        It represents the credit strength of the entity on its own, without potential government backing, parent company support, or other external enhancements."""
    )
    moodys_long: Optional[str] = Field(
        description="The Moodys long-term rating of the creditworthiness of the associated bond."
    )
    orig_principal_amount: Optional[float] = Field(
        description="This is the bond's face value and not its market value."
    )
    is_general_obligation: Optional[bool] = Field(
        description="General obligation bonds are issued to raise funds right away to cover costs, while revenue bonds are issued to finance infrastructure projects."
    )
    muni_issue_type: Optional[Literal[tuple(VALID_MUNI_ISSUE_TYPES)]] = Field(
        default=None,
        description="This is an enumeration of whether this municipal bond is one of a set of enumerated types and otherwise None. Must be one of: " + ", ".join(VALID_MUNI_ISSUE_TYPES)
    )

    @validator('muni_issue_type', pre=True)
    def validate_muni_issue_type(cls, v):
        if v not in VALID_MUNI_ISSUE_TYPES:
            print(f"Warning: LLM returned invalid value for muni_issue_type ('{v}'). Forcing to None/null.")
            return None
        return v
    state_tax_status: Optional[Literal[
        "Unknown", "Tax Exempt", "No Indication in the Official Document", "Taxable"
    ]] = Field(
        description="""This is an enumeration of the most common state tax statuses of municipal bonds representing the tax status of the bond in the state it was issue."""
    )
    purpose_class: Optional[Literal[
        "Authority",
        "Bond Anticipation Note",
        "Building",
        "Capital Loan Notes",
        "Certificates Of Participation",
        "Corporate Purpose",
        "Drainage District",
        "Economic Development Revenue",
        "Education",
        "Environment",
        "Equipment",
        "Federal Aid Note",
        "Fire District",
        "Flood Water Sewer Disposal",
        "General Purpose",
        "Grant Anticipation Note",
        "Health",
        "Housing",
        "Improvement",
        "Industrial Development Revenue",
        "Library District",
        "Metropolitan District",
        "Miscellaneous",
        "Municipal Bond Bank",
        "Municipal Utilities District",
        "Park District",
        "Parking Authority",
        "Pollution Control Revenue",
        "Pool Financing Authority",
        "Promissory Note",
        "Public Housing Authority",
        "Public Utility District",
        "Racetrack/Casino",
        "Recreation Authority",
        "Revenue Anticipation Note",
        "Sanitation District",
        "School District",
        "Special Assessment",
        "Special Obligation",
        "State and Federal Anticipation Note",
        "State Anticipation Notes",
        "State Store",
        "Tax and Revenue Anticipation",
        "Tax Anticipation Note",
        "Tax Revenue",
        "Temporary Notes",
        "Transportation",
        "Tribal Bonds",
        "Utility",
        "Various Purpose",
        "Veterans",
        "Warrants",
    ]] = Field(
        description="""This is an enumeration of common top-level types for raising funds via municipal bonds. 
        Sub-types are defined in purpose_sub_class."""
    )

    @validator('purpose_class', pre=True)
    def set_null_purpose_class_if_not_in_literal(cls, v):
        if v not in cls.__fields__['purpose_class'].type_.__args__:
            return None
        return v

    purpose_sub_class: Optional[Literal[
        "None",
        "Acute Care",
        "Air Transport",
        "Aircraft (Mnfc/Supplies)",
        "Airline/Airport",
        "Assisted Living",
        "Atmosphere/Space",
        "Authority",
        "Automotive (Mnfc/Supplies)",
        "Bridge and Toll Road",
        "Building",
        "Building Supplies",
        "Bus",
        "Cement",
        "Chemical",
        "College",
        "Combined",
        "Computer (Mnfc/Supplies)",
        "Construction",
        "Continuing Care Retirement Center",
        "Convention Center",
        "Correctional Facility",
        "Delinquent (Property Tax)",
        "Development",
        "District",
        "Economic Development",
        "Education",
        "Electric",
        "Energy Conservation",
        "Environment",
        "Equipment",
        "Excise Tax (Sales Beer Luxury)",
        "Facility",
        "Financial",
        "Fire",
        "Flood",
        "Food Products",
        "Franchise Tax",
        "Freight Forwarding",
        "Furniture",
        "Gaming",
        "General Utility",
        "Golf",
        "Harbor/Channel",
        "Health",
        "Highway (No Toll Is Paid)",
        "Hospital",
        "Hospital System Bonds",
        "Hotel/Motel/Inn",
        "Housing",
        "Improvement",
        "Industrial Development",
        "Lease",
        "Life Care",
        "Liquor (Ohio)",
        "Lumber",
        "Mall",
        "Manufacturing",
        "Marine Terminal",
        "Mass Transit",
        "Metal (Mnfc/Supplies)",
        "Mining",
        "Motor",
        "Multi",
        "Municipal",
        "Natural Gas",
        "Non-Profit",
        "Nuclear",
        "Nursing Home",
        "Office",
        "Oil/Gas",
        "Osteopathic",
        "Paper/Forest Products",
        "Parking Authority/Garage",
        "Pharmaceutical",
        "Plastics",
        "Pollution Control",
        "Pooled Financing",
        "Port Authority",
        "Power",
        "Preservation/Conservation",
        "Private College",
        "Psychiatric",
        "Public Facilities Authority",
        "Public Finance Authority",
        "Public Power/Utility",
        "Public University",
        "Publishing",
        "Railroad",
        "Real Estate",
        "Recreational Facility",
        "Recycling",
        "Redevelopment",
        "Rehabilitation",
        "Resource Recovery",
        "Restaurant",
        "Restaurant",
        "Retail",
        "Roadway/Street",
        "Rubber",
        "School",
        "Senior Housing",
        "Services",
        "Sewer",
        "Shipping",
        "Single",
        "Solid Waste Disposal",
        "Special Tax",
        "Stadium",
        "State Appropriated Tobacco",
        "Steel",
        "Student Loan",
        "Supermarket",
        "Tax Allocation",
        "Tax Increment",
        "Technology",
        "Telecommunication",
        "Tobacco",
        "Transportation",
        "Trucking",
        "Turnpike",
        "University",
        "Utility",
        "Various Purpose",
        "Water",
        "Charter School",
        "Lottery",
        "Student Housing",
        "Water & Sewer",
        "Essential Workforce Housing Single-Family",
        "Essential Workforce Housing Multi-Family",
        "Prepaid Electric",
        "Prepaid Gas",
    ]] = Field(
        description="""This is an enumeration of common sub-types of reason for raising funds via municipal bonds. 
        Primary purpose classes are defined in purpose_class. If the purpose_class is None, this field should be None. If the purpose sub-class is not one of the listed options, just leave this field blank."""
    )

    @validator('purpose_sub_class', pre=True)
    def set_none_purpose_sub_class_if_not_in_literal(cls, v):
        if v not in cls.__fields__['purpose_sub_class'].type_.__args__:
            return "None"
        return v

    par_call_price: Optional[float] = Field(
        description="""The typical case here is when the bond is callable at a premium at an earlier date, and callable at par at a later date.  
        So for example the bond is callable in 2030 at 102, in 2031 at 101, and in 2032 and thereafter at 100.   The next_call_date would be 2030, and the par_call_date would be 2032.  
        For what it is worth, the YTW conventions only use the next_call_date and the par_call_date.  If there is an intermediate call date, such as the 2031 at 101 in the example above, that date isn’t considered.  
        This is the reason that there is only ever a next_call_date and a par_call_date."""
    )
    interest_payment_frequency: Optional[Literal[tuple(VALID_INTEREST_PAYMENT_FREQUENCIES)]] = Field(
        default=None,
        description="How often this bond will be paid out. Must be one of: " + ", ".join(VALID_INTEREST_PAYMENT_FREQUENCIES)
    )
    @validator('interest_payment_frequency', pre=True)
    def validate_interest_payment_frequency(cls, v):
        if v not in VALID_INTEREST_PAYMENT_FREQUENCIES:
            print(f"Warning: LLM returned invalid value for interest_payment_frequency ('{v}'). Forcing to None/null.")
            return None
        return v
    call_timing_in_part: Optional[Literal[
        "Unknown",
        "Any Time",
        "On Payment Dates",
        "Monthly",
        "Not callable in-whole",
        "Specific Dates",
        "On record date",
        "Any interest adjustment date",
        "Quarterly",
        "Semi-annually",
        "Under Certain Circumstances",
        "Payable on Dividend Dates",
    ]] = Field(
        description="The frequency at which a bond is callable in part, according to its call schedule."
    )
    muni_security_type: Optional[Literal[
        "Unknown",
        "Special assessment",
        "Double barreled",
        "Lease-rental",
        "Fuel/vehicle tax",
        "Unlimited G.O.",
        "Limited G.O.",
        "Other",
        "Revenue",
        "Sales/excise tax",
        "Tax allocation/increment",
        "U.S. government-backed",
        "Tobacco state appropriated",
        "Tobacco settlement non-appropriated",
        "Federal grant",
        "Cigarette tax",
        "Hotel tax",
        "Miscellaneous tax",
        "Personal income tax",
        "Pilot",
    ]] = Field(
        description="A Description of the type of securities (for generous definitions of securities) available to fund repayment of the bond."
    )
    @validator('muni_security_type', pre=True)
    def set_unknownmuni_security_type_if_not_in_literal(cls, v):
        if v not in cls.__fields__['muni_security_type'].type_.__args__:
            return "Unknown"
        return v


    last_period_accrues_from_date: Optional[date] = Field(
        description="The commencement date of the final coupon period prior to maturity"
    )
    escrow_exists: Optional[bool] = Field(
        description="""This flag indicates whether the bond has a dedicated escrow account used for repayment of funds (and often funded by the security type of the bond). 
        Possible values are True and False."""
    )
    first_coupon_date: Optional[date] = Field(
        description="The prospectus provided first date that an interest payment will be made within each coupon type"
    )



class DeconstructedBondSeriesInfo(BaseModel):
    """
    Represents information about a bond series within a municipal bond offering.
    """

    series_name: str = Field(
        description="""A Municipal bond offering described in an official statement will often have a number of different sub-offerings called a "series".  
        Each series will have its own associated maturity, amount, interest rate, price or yield, and CUSIP."""
    )
    delivery_date: date = Field(
        description="""Bond Delivery Date means the date of initial delivery of the Bonds by the Issuer to the Bond Registrar. 
        Bond Delivery Date means the date on which a Series of Bonds is originally issued and delivered to the original purchasers thereof."""
    )
    cusip_list_for_series: List[str] = Field(
        description="A list of bond issue identifiers (CUSIP numbers ) within this series."
    )
    @validator('cusip_list_for_series', pre=True)
    def validate_cusip_list(cls, v: List[str], values: dict, field: Field) -> List[str]:
        if not isinstance(v, list):
            raise ValueError('cusip_list_for_series must be a list')

        # Get the calculate_cusip_check_digit function from the class attributes
        calculate_check_digit: Callable[[str], str] = getattr(cls, 'calculate_cusip_check_digit', calculate_cusip_check_digit)

        valid_cusips = []

        for cusip in v:
            try:
                if not re.match(r'^[0-9A-Z]{9}$', cusip):
                    raise ValueError(f'CUSIP {cusip} must be exactly 9 alphanumeric characters')

                first_eight = cusip[:8]
                calculated_check_digit = calculate_check_digit(first_eight)

                if calculated_check_digit != cusip[8]:
                    raise ValueError(f'Invalid check digit for CUSIP {cusip}. Expected {calculated_check_digit}, but got {cusip[8]}')

                valid_cusips.append(cusip)
            except ValueError as e:
                warnings.warn(f"Validation failed for CUSIP {cusip}: {str(e)}. This CUSIP will be excluded from the list.")

        return valid_cusips

    class Config:
        arbitrary_types_allowed = True
    


